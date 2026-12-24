"""실전 신호 자동 기록부 (Live Signal Ledger).

매일 장마감 갱신(`live_screen.py`)이 끝나면 그날 새로 포착된 🟢 매수·🟡 관심 신호를
`data/live-signal-ledger.json`에 중복 없이 누적하고, 이후 거래일이 지나는 대로
5거래일·10거래일(`HOLD_DAYS=10`, 감사 `audit_300.py`와 같은 기준) 결과를 자동 갱신한다.

기록 규칙
- 등급: 오늘(기준일) 원신호 행이 `B+D+E` 단계를 통과하고 `S+` 4조건까지 참이면 `🟢 매수`,
  아니면 `🟡 관심`(앱 표의 `elite_badge.judge`와 같은 규칙).
- 중복 방지 키: `cohort:ticker:signal_date` — 같은 종목·같은 날 신호는 한 번만 남는다.
- 신호일 종가(`signal_close`)와 `live_screen._plan_levels`의 목표가(`take`)·손절가(`stop`)를
  그대로 기록한다. 진입 기준가(`entry_open`)는 다음 거래일 시초가다.
- 결과는 두 가지를 분리해서 집계한다.
    * 방향 적중: 신호일 종가 → h거래일 뒤 종가가 올랐는지 (방향만 본 값)
    * 실제 매수 수익률: 다음 거래일 시초가 → h거래일 뒤 종가 수익률
      (왕복비용 0.35% 가정 전 `entry_return_pct`, 후 `entry_net_return_pct`)
- 같은 기간 코스피(KOSPI) 등락률과의 차이(`excess_vs_kospi_pct`)를 함께 기록한다.
  코스피에 그 날짜 봉이 없으면(미국 종목 등) 그 날짜 또는 직전 거래일 종가를 쓴다.
- 목표/손절 도달은 일봉 고가·저가 기준이고, 같은 날 양쪽에 닿으면 손절을 먼저 친다
  (`audit_300.simulate_exit`과 같은 보수적 순서). 목표/손절은 신호일 다음 거래일부터
  최대 10거래일 안에서 본다.
- 실전 신호가 없으면 가짜·임의 기록을 만들지 않는다. `signals`는 빈 목록으로 둔다.

사용법:
  python live_signal_ledger.py --status     # 기록부 요약만 확인
  python live_signal_ledger.py --init-empty # 빈 기록부 파일 생성(초기 상태)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

import s_plus_pattern
import strict_json

LEDGER_PATH = Path("data/live-signal-ledger.json")
SCHEMA_VERSION = 1
KIND = "live_signal_ledger"
HOLD_DAYS = 10
HORIZONS = (5, 10)
COST_PCT = 0.35            # audit_300.COST_PCT와 같은 왕복 비용 가정(%)
GRADE_BUY = "🟢 매수"
GRADE_WATCH = "🟡 관심"
GRADES = (GRADE_BUY, GRADE_WATCH)

EMPTY_BUY_MESSAGE = "아직 누적된 실전 🟢 매수 신호 0건 — 다음 신호 발생 시 자동 기록·추적됩니다"
RULE_NOTES = (
    "신호일 종가에서 기록하고, 진입 기준가는 다음 거래일 시초가입니다. 실제 체결·세금·슬리피지는 별개입니다.",
    "방향 적중(신호일 종가→h거래일 종가)과 실제 매수 수익률(다음 거래일 시초가→h거래일 종가)은 분리 집계합니다.",
    "목표/손절 도달은 일봉 고가·저가 기준이며 같은 날 양쪽에 닿으면 손절을 먼저 칩니다.",
    "실전 누적 표본이 적을 때는 비율을 확정 성과로 보지 마세요. 연구·검증용 기록이며 투자 권유가 아닙니다.",
)

# B+D+E 차단 사유 코드 → 화면 문장(감사 게이트 코드는 그대로 둔다).
_REASON_TEXT = {
    "MARKET_REGIME_RISK_OFF": "시장 위험국면(RISK_OFF) — 신규 진입 차단",
    "PERIODIC_REPORT_TOO_RECENT": "정기보고서 제출 후 대기 거래일 미달",
    "BAD_TITLE_WITHIN_60_DAYS": "60거래일 내 악성 공시",
    "MISSING_DISCLOSURE_FEATURES": "공시 데이터 없음",
    "EARNINGS_THRESHOLD_NOT_MET": "실적 기준 미달",
    "STAGE_NOT_EVALUATED": "단계 미평가",
}


def _timestamp(now=None):
    stamp = pd.Timestamp.now(tz="Asia/Seoul") if now is None else pd.Timestamp(now)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("Asia/Seoul")
    return stamp.tz_convert("Asia/Seoul")


def _num(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _round(value, digits=3):
    number = _num(value)
    return None if number is None else round(number, digits)


def signal_key(cohort, ticker, signal_date):
    return f"{cohort}:{ticker}:{signal_date}"


def grade_of(row):
    """오늘 원신호 행의 등급. 앱 표의 🟢 매수 기준(B+D+E + S+ 4조건)과 같다."""
    stages = (row or {}).get("stages") or {}
    bde = stages.get("B+D+E") or {}
    elite = (row or {}).get("elite")
    if bde.get("accepted") is True and isinstance(elite, dict) and elite.get("s_plus") is True:
        return GRADE_BUY
    return GRADE_WATCH


def grade_reason(row):
    """🟡 관심으로 내려간 사유 한 줄(🟢 매수면 None)."""
    stages = (row or {}).get("stages") or {}
    bde = stages.get("B+D+E") or {}
    elite = (row or {}).get("elite")
    if bde.get("accepted") is not True:
        code = bde.get("reason") or "STAGE_NOT_EVALUATED"
        return "B+D+E 미통과: " + _REASON_TEXT.get(code, str(code))
    if not isinstance(elite, dict):
        return s_plus_pattern.MISSING_TEXT
    failed = s_plus_pattern.failed_text(elite)
    return failed or "S+ 조건 미달"


def empty_ledger(now=None):
    """초기 빈 기록부. 실전 신호가 없을 때는 빈 목록 그대로 둔다(가짜 기록 금지)."""
    stamp = _timestamp(now).isoformat()
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": KIND,
        "created_at_kst": stamp,
        "updated_at_kst": stamp,
        "hold_days": HOLD_DAYS,
        "horizons": list(HORIZONS),
        "cost_round_trip_pct": COST_PCT,
        "notes": list(RULE_NOTES),
        "signals": [],
        "summary": summarize([], updated_at_kst=stamp),
    }


def load_ledger(path=LEDGER_PATH):
    """기록부 파일을 읽는다. 없거나 깨져 있으면 None."""
    target = Path(path)
    if not target.exists():
        return None
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    if not isinstance(data.get("signals", []), list):
        return None
    data.setdefault("signals", [])
    return data


def write_ledger(ledger, path=LEDGER_PATH):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(strict_json.dumps(ledger), encoding="utf-8")
    os.replace(tmp, target)
    return target


def new_record(row, cohort, now=None):
    """오늘 원신호 행 하나를 기록부 레코드로 만든다(아직 다음 거래일 시세 없음)."""
    stamp = _timestamp(now).isoformat()
    elite = row.get("elite") if isinstance(row.get("elite"), dict) else {}
    grade = grade_of(row)
    return {
        "id": signal_key(cohort, row.get("ticker"), row.get("signal_date")),
        "cohort": cohort,
        "ticker": str(row.get("ticker")),
        "name": row.get("name") or str(row.get("ticker")),
        "grade": grade,
        "grade_reason": None if grade == GRADE_BUY else grade_reason(row),
        "grade_history": [],
        "signal_date": str(row.get("signal_date")),
        "strategy": row.get("strategy"),
        "patterns": list(row.get("patterns") or []),
        "pattern_label": row.get("pattern_label"),
        "signal_close": _round(row.get("close"), 2),
        "stop": _round(row.get("stop"), 2),
        "take": _round(row.get("take"), 2),
        "risk_pct": _round(row.get("risk_pct"), 2),
        "rr_planned": _num(row.get("rr_planned")),
        "market_regime": row.get("market_regime"),
        "s_plus": bool(elite.get("s_plus") is True),
        "s_plus_failed": (s_plus_pattern.failed_text(elite) or None) if elite else s_plus_pattern.MISSING_TEXT,
        # 관측 로그 전용: 신호일 기관 수급 결측 시 직전 확정치와 사유(판정에는 미사용).
        "inst_buy_d1_fallback": elite.get("inst_buy_d1_fallback"),
        "inst_buy_d1_fallback_date": elite.get("inst_buy_d1_fallback_date"),
        "inst_buy_d1_fallback_reason": elite.get("inst_buy_d1_fallback_reason"),
        "recorded_at_kst": stamp,
        "last_updated_kst": stamp,
        "entry_date": None,
        "entry_open": None,
        "entry_gap_pct": None,
        "tracking_status": "WAITING_ENTRY",
        "trading_days_tracked": 0,
        "first_event": None,
        "first_event_date": None,
        "first_event_day": None,
        "outcomes": {"5d": None, "10d": None},
        "last_observed": None,
        "notes": [],
    }


def _normalized_index(frame):
    return pd.DatetimeIndex(pd.to_datetime(frame.index)).normalize()


def _position(index, date_text):
    try:
        stamp = pd.Timestamp(date_text).normalize()
    except (TypeError, ValueError):
        return None
    pos = int(index.searchsorted(stamp))
    if pos < len(index) and index[pos] == stamp:
        return pos
    return None


def _kospi_close_series(kospi_frame):
    """코스피 지수 프레임에서 Close 시계열(정규화 날짜 인덱스)을 꺼낸다."""
    if kospi_frame is None or not isinstance(kospi_frame, pd.DataFrame) or kospi_frame.empty:
        return None
    if "Close" not in kospi_frame.columns:
        return None
    series = pd.to_numeric(kospi_frame["Close"], errors="coerce")
    series.index = _normalized_index(kospi_frame)
    series = series[~series.index.duplicated(keep="last")].sort_index()
    return series


def _close_on_or_before(series, date_text):
    if series is None or len(series) == 0:
        return None
    try:
        stamp = pd.Timestamp(date_text).normalize()
    except (TypeError, ValueError):
        return None
    pos = int(series.index.searchsorted(stamp, side="right")) - 1
    if pos < 0:
        return None
    return _num(series.iloc[pos])


def update_record(record, frame=None, kospi_close=None, now=None):
    """기록 한 건의 진입·수익률·목표/손절 도달을 현재 시세까지 갱신한다(record 수정)."""
    record["last_updated_kst"] = _timestamp(now).isoformat()
    notes = record.setdefault("notes", [])
    if frame is None or not isinstance(frame, pd.DataFrame) or frame.empty:
        if "price_history_unavailable" not in notes:
            notes.append("price_history_unavailable")
        return record
    if not {"Open", "High", "Low", "Close"}.issubset(set(frame.columns)):
        if "price_columns_missing" not in notes:
            notes.append("price_columns_missing")
        return record
    idx = _normalized_index(frame)
    pos = _position(idx, record.get("signal_date"))
    if pos is None:
        if "signal_date_missing_in_price_history" not in notes:
            notes.append("signal_date_missing_in_price_history")
        return record
    for key in ("price_history_unavailable", "price_columns_missing",
                "signal_date_missing_in_price_history"):
        if key in notes:
            notes.remove(key)
    signal_close = _num(record.get("signal_close"))
    if signal_close is None:
        signal_close = _num(frame["Close"].iloc[pos])
        record["signal_close"] = _round(signal_close, 2)
    stop = _num(record.get("stop"))
    take = _num(record.get("take"))
    total = len(frame)
    after = total - 1 - pos
    record["trading_days_tracked"] = int(min(max(after, 0), HOLD_DAYS))
    if after <= 0:
        record["tracking_status"] = "WAITING_ENTRY"
        record["entry_date"] = None
        record["entry_open"] = None
        record["entry_gap_pct"] = None
        record["first_event"] = None
        record["first_event_date"] = None
        record["first_event_day"] = None
        record["outcomes"] = {"5d": None, "10d": None}
        record["last_observed"] = {"date": str(idx[pos].date()),
                                   "close": _round(frame["Close"].iloc[pos], 2),
                                   "bars_after_signal": 0}
        return record
    entry_idx = pos + 1
    entry_open = _num(frame["Open"].iloc[entry_idx])
    entry_date = str(idx[entry_idx].date())
    record["entry_date"] = entry_date
    record["entry_open"] = _round(entry_open, 2)
    record["entry_gap_pct"] = (_round(100 * (entry_open / signal_close - 1), 3)
                               if entry_open and signal_close else None)
    # 목표/손절 도달 스캔: 신호일 다음 거래일 시초가부터 최대 HOLD_DAYS거래일.
    # 같은 날 양쪽에 닿으면 손절을 먼저 친다(audit_300.simulate_exit와 같은 보수적 순서).
    end_idx = min(pos + HOLD_DAYS, total - 1)
    event = None
    if stop is not None and take is not None and stop < take and entry_open is not None:
        for j in range(entry_idx, end_idx + 1):
            op = _num(frame["Open"].iloc[j])
            hi = _num(frame["High"].iloc[j])
            lo = _num(frame["Low"].iloc[j])
            if op is None or hi is None or lo is None:
                continue
            if op <= stop:
                event = ("stop_gap", j)
                break
            if op >= take:
                event = ("take_gap", j)
                break
            if lo <= stop:
                event = ("stop", j)
                break
            if hi >= take:
                event = ("take", j)
                break
    if event:
        record["first_event"] = event[0]
        record["first_event_date"] = str(idx[event[1]].date())
        record["first_event_day"] = int(event[1] - pos)
    else:
        record["first_event"] = None
        record["first_event_date"] = None
        record["first_event_day"] = None
    outcomes = {}
    kospi_base = _close_on_or_before(kospi_close, record.get("signal_date"))
    for horizon in HORIZONS:
        key = f"{horizon}d"
        if pos + horizon > total - 1:
            outcomes[key] = None
            continue
        j = pos + horizon
        close_h = _num(frame["Close"].iloc[j])
        horizon_date = str(idx[j].date())
        direction_return = (100 * (close_h / signal_close - 1)
                            if close_h is not None and signal_close else None)
        entry_return = (100 * (close_h / entry_open - 1)
                        if close_h is not None and entry_open else None)
        kospi_h = _close_on_or_before(kospi_close, horizon_date)
        kospi_return = (100 * (kospi_h / kospi_base - 1)
                        if kospi_h is not None and kospi_base else None)
        in_window = event if (event and event[1] <= j) else None
        event_name = in_window[0] if in_window else None
        outcomes[key] = {
            "as_of_date": horizon_date,
            "close": _round(close_h, 2),
            "direction_return_pct": _round(direction_return, 3),
            "direction_hit": (bool(direction_return > 0) if direction_return is not None else None),
            "entry_return_pct": _round(entry_return, 3),
            "entry_net_return_pct": (_round(entry_return - COST_PCT, 3)
                                     if entry_return is not None else None),
            "kospi_return_pct": _round(kospi_return, 3),
            "excess_vs_kospi_pct": (_round(direction_return - kospi_return, 3)
                                    if direction_return is not None and kospi_return is not None else None),
            "entry_excess_vs_kospi_pct": (_round(entry_return - kospi_return, 3)
                                          if entry_return is not None and kospi_return is not None else None),
            "target_hit": event_name in ("take", "take_gap"),
            "stop_hit": event_name in ("stop", "stop_gap"),
            "first_event": event_name,
            "first_event_date": str(idx[in_window[1]].date()) if in_window else None,
        }
    record["outcomes"] = outcomes
    if event:
        record["tracking_status"] = ("CLOSED_TARGET" if event[0] in ("take", "take_gap")
                                     else "CLOSED_STOP")
    elif after >= HOLD_DAYS:
        record["tracking_status"] = "CLOSED_TIME"
    else:
        record["tracking_status"] = "TRACKING"
    last_idx = total - 1
    record["last_observed"] = {"date": str(idx[last_idx].date()),
                               "close": _round(frame["Close"].iloc[last_idx], 2),
                               "bars_after_signal": int(after)}
    return record


def _grade_summary(signals, grade):
    items = [r for r in signals if r.get("grade") == grade]
    block = {
        "n": len(items),
        "with_entry_n": sum(1 for r in items if r.get("entry_open") is not None),
        "waiting_entry_n": sum(1 for r in items if r.get("tracking_status") == "WAITING_ENTRY"),
        "tracking_n": sum(1 for r in items if r.get("tracking_status") == "TRACKING"),
        "closed_n": sum(1 for r in items if str(r.get("tracking_status") or "").startswith("CLOSED")),
        "target_hit_n": sum(1 for r in items if r.get("first_event") in ("take", "take_gap")),
        "stop_hit_n": sum(1 for r in items if r.get("first_event") in ("stop", "stop_gap")),
    }
    for horizon in HORIZONS:
        key = f"{horizon}d"
        outcomes = [r["outcomes"][key] for r in items
                    if isinstance((r.get("outcomes") or {}).get(key), dict)]
        direction_vals = [o for o in outcomes if o.get("direction_return_pct") is not None]
        entry_vals = [o for o in outcomes if o.get("entry_return_pct") is not None]
        excess_vals = [o for o in outcomes if o.get("excess_vs_kospi_pct") is not None]
        entry_excess_vals = [o for o in outcomes if o.get("entry_excess_vs_kospi_pct") is not None]
        hits = sum(1 for o in direction_vals if o.get("direction_hit") is True)
        wins = sum(1 for o in entry_vals if o["entry_return_pct"] > 0)
        block[f"completed_{horizon}d_n"] = len(outcomes)
        block[f"direction_{horizon}d"] = {
            "evaluated_n": len(direction_vals),
            "hits_n": hits,
            "hit_rate_pct": round(100.0 * hits / len(direction_vals), 2) if direction_vals else None,
            "avg_return_pct": (round(float(np.mean([o["direction_return_pct"] for o in direction_vals])), 3)
                               if direction_vals else None),
            "avg_excess_vs_kospi_pct": (round(float(np.mean([o["excess_vs_kospi_pct"] for o in excess_vals])), 3)
                                        if excess_vals else None),
            "target_hit_n": sum(1 for o in outcomes if o.get("target_hit") is True),
            "stop_hit_n": sum(1 for o in outcomes if o.get("stop_hit") is True),
        }
        block[f"entry_{horizon}d"] = {
            "evaluated_n": len(entry_vals),
            "avg_return_pct": (round(float(np.mean([o["entry_return_pct"] for o in entry_vals])), 3)
                               if entry_vals else None),
            "avg_net_return_pct": (round(float(np.mean([o["entry_net_return_pct"] for o in entry_vals])), 3)
                                   if entry_vals else None),
            "win_rate_pct": round(100.0 * wins / len(entry_vals), 2) if entry_vals else None,
            "avg_excess_vs_kospi_pct": (round(float(np.mean([o["entry_excess_vs_kospi_pct"] for o in entry_excess_vals])), 3)
                                        if entry_excess_vals else None),
        }
    return block


def summarize(signals, updated_at_kst=None):
    """기록부 요약. 방향 적중과 실제 매수 수익률을 등급별로 분리해 집계한다."""
    rows = [r for r in (signals or []) if isinstance(r, dict)]
    status_counts = {}
    for row in rows:
        status = str(row.get("tracking_status") or "UNKNOWN")
        status_counts[status] = status_counts.get(status, 0) + 1
    by_grade = {grade: _grade_summary(rows, grade) for grade in GRADES}
    return {
        "updated_at_kst": updated_at_kst,
        "total_n": len(rows),
        "buy_n": by_grade[GRADE_BUY]["n"],
        "watch_n": by_grade[GRADE_WATCH]["n"],
        "status_counts": status_counts,
        "by_grade": by_grade,
        "empty_buy_message": EMPTY_BUY_MESSAGE if by_grade[GRADE_BUY]["n"] == 0 else None,
        "note": ("방향 적중 = 신호일 종가 → h거래일 뒤 종가 상승 여부. 실제 매수 수익률 = "
                 "다음 거래일 시초가 → h거래일 뒤 종가(왕복비용 0.35% 전·후 병기). "
                 "두 값을 섞어 하나의 승률로 읽지 않습니다."),
    }


def update_ledger(output, frames=None, macro=None, ledger_path=LEDGER_PATH, now=None,
                  kospi_frame=None):
    """오늘 라이브 결과(output)에서 새 신호를 기록하고 기존 신호의 결과를 갱신한다."""
    frames = frames or {}
    ledger = load_ledger(ledger_path)
    if ledger is None:
        ledger = empty_ledger(now)
    ledger.setdefault("notes", list(RULE_NOTES))
    ledger["hold_days"] = HOLD_DAYS
    ledger["horizons"] = list(HORIZONS)
    ledger["cost_round_trip_pct"] = COST_PCT
    stamp = _timestamp(now)
    stamp_text = stamp.isoformat()
    existing = {str(r.get("id")): r for r in ledger.get("signals") or [] if isinstance(r, dict)}
    new_ids = []
    for cohort, block in ((output or {}).get("cohorts") or {}).items():
        if not isinstance(block, dict):
            continue
        block_bar = block.get("signal_bar_date")
        for row in block.get("today_signals") or []:
            if not isinstance(row, dict) or not row.get("ticker") or not row.get("signal_date"):
                continue
            # 시세 차단 및 위험국면은 매수/관심 표시 대상이 아니다.
            if row.get("quote_blocked") or row.get("market_regime") == "RISK_OFF" or (block.get("diagnostics") or {}).get("market_regime") == "RISK_OFF":
                continue
            # 오늘(기준일)에 새로 뜬 원신호만 새로 기록한다.
            if block_bar and str(row.get("signal_date")) != str(block_bar):
                continue
            record_id = signal_key(cohort, row.get("ticker"), row.get("signal_date"))
            if record_id in existing:
                record = existing[record_id]
                grade = grade_of(row)
                if record.get("grade") != grade:
                    record.setdefault("grade_history", []).append(
                        {"at_kst": stamp_text, "from": record.get("grade"), "to": grade})
                    record["grade"] = grade
                    record["grade_reason"] = None if grade == GRADE_BUY else grade_reason(row)
                continue
            record = new_record(row, cohort, now=stamp)
            existing[record_id] = record
            new_ids.append(record_id)
    ledger["signals"] = sorted(existing.values(),
                               key=lambda r: (str(r.get("signal_date") or ""),
                                              str(r.get("cohort") or ""),
                                              str(r.get("ticker") or "")))
    if kospi_frame is None:
        kospi_frame = (macro or {}).get("KOSPI") if isinstance(macro, dict) else None
    kospi_close = _kospi_close_series(kospi_frame)
    for record in ledger["signals"]:
        ticker = str(record.get("ticker"))
        frame = frames.get(record.get("ticker")) if record.get("ticker") in frames else frames.get(ticker)
        update_record(record, frame=frame, kospi_close=kospi_close, now=stamp)
    ledger["created_at_kst"] = ledger.get("created_at_kst") or stamp_text
    ledger["updated_at_kst"] = stamp_text
    ledger["last_run_new_signal_ids"] = new_ids
    ledger["summary"] = summarize(ledger["signals"], updated_at_kst=stamp_text)
    write_ledger(ledger, ledger_path)
    return ledger


def status(path=LEDGER_PATH):
    ledger = load_ledger(path)
    if ledger is None:
        print("NO_LEDGER " + str(path))
        return 1
    summary = ledger.get("summary") or summarize(ledger.get("signals") or [])
    print(json.dumps({
        "path": str(path),
        "updated_at_kst": ledger.get("updated_at_kst"),
        "hold_days": ledger.get("hold_days", HOLD_DAYS),
        "total_n": summary.get("total_n"),
        "buy_n": summary.get("buy_n"),
        "watch_n": summary.get("watch_n"),
        "status_counts": summary.get("status_counts"),
        "empty_buy_message": summary.get("empty_buy_message"),
        "by_grade": summary.get("by_grade"),
    }, ensure_ascii=False, indent=1))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="실전 신호 자동 기록부 (Live Signal Ledger)")
    parser.add_argument("--path", default=str(LEDGER_PATH), help="기록부 JSON 경로")
    parser.add_argument("--status", action="store_true", help="기록부 요약만 출력")
    parser.add_argument("--init-empty", action="store_true", help="빈 기록부 파일 생성")
    args = parser.parse_args(argv)
    if args.init_empty:
        if Path(args.path).exists():
            print("EXISTS " + args.path + " (덮어쓰지 않음)")
            return 0
        write_ledger(empty_ledger(), args.path)
        print("WROTE " + args.path)
        return 0
    return status(args.path)


if __name__ == "__main__":
    raise SystemExit(main())
