"""나스닥100·TIGER 커버드콜 ETF·SOXL 화면용 '연구 매수' 배지.

왜 필요한가
- 코스피·코스닥의 정예(`B+D+E+S+`, ELITE-S+UPC 73.8%대)는 DART 공시·OpenDART 실적과
  외국인·기관 수급 위에 서 있어 미국 종목·ETF에는 적용되지 않는다. 그래서 나스닥 표에는
  원래 🟢 매수가 하나도 뜨지 않았다(전부 '평가 대상 아님').
- 2026-12-03 사용자 선택: 나스닥100은 `us_etf_elite_audit.py`가 개발구간에서만 고른
  `DIP_deep_idxpb_band`(상승추세 + 20일선 1.5~4% 눌림 반등 + QQQ 200일선 위·20일 조정)를
  화면 기준으로 쓰되, **기대 승률 55% 안팎(연구)**으로만 표기하고 검증 표본 30건 전에는
  '연구' 꼬리표를 떼지 않는다. TIGER 커버드콜 2종과 SOXL은 기준 없음(표본 부족)으로 둔다.

표시 규칙
- 나스닥100 종목이 연구 기준을 통과하면 표 배지에 `🟢 매수(연구)`를 쓴다.
  단, 원신호가 매도(🔴)이거나 시세 미검증·데이터 부족으로 매수를 잠근 행은 올리지 않는다.
- 통과하지 못한 행은 원신호 그대로 두고, 원신호가 🟢 매수였으면 🟡 관심으로 내린다.
- TIGER 커버드콜 2종(472150·0262B0)과 SOXL은 `표본 부족(기준 없음)`으로 적고 배지를 주지 않는다.
- 판정 자료가 없으면(QQQ 조회 실패·가격 이력 부족) 🟢 매수를 잠근다(안전 기본값).

숫자 출처는 `data/us-etf-elite-audit.json`의 `cohorts.NASDAQ100.recommended` 하나뿐이며,
여기서 승률을 새로 계산하거나 올림하지 않는다. 70% 정예(코스피·코스닥 전용)와 섞어 쓰지 않는다.
"""
from __future__ import annotations

import pandas as pd

import signal_badge
import quote_gate
import us_etf_elite_audit as research

STAGE = research.RECOMMENDED["NASDAQ100"]["stage"]      # DIP_deep_idxpb_band
EXIT_SPEC = research.RECOMMENDED["NASDAQ100"]["exit_spec"]  # swing2.0
COHORT = "NASDAQ100"
INDEX_KEY = "QQQ"
MIN_BARS = 222  # _trigger_state가 요구하는 200일선 + 20일 여유

BADGE = signal_badge.BUY_RESEARCH
JUDGE_COLUMN = "나스닥100 연구 판정"
STATE_COLUMN = "나스닥100 연구 상태"

PASSED = "통과"
FAILED = "미통과"
NO_BASELINE = "표본 부족(기준 없음)"
NO_DATA = "판정 자료 없음"

# 감사 JSON(cohorts.NASDAQ100.recommended)과 같은 값. 승률은 소수 첫째 자리로만 반올림한다.
STATS = {
    "development": {"trades": 74, "win_rate_pct": 56.8, "profit_factor": 1.38},
    "validation": {"trades": 11, "win_rate_pct": 54.5, "profit_factor": 2.29},
    "diagnostic": {"trades": 6, "win_rate_pct": 66.7},
}
EXPECTED_WIN_TEXT = "기대 승률 55% 안팎"

# 기준을 만들 수 없는 종목과 그 이유. 감사 보고서 §5·§6 문장을 화면 길이로 줄였다.
NO_BASELINE_TICKERS = {
    "472150": "TIGER 배당커버드콜액티브 — 2023-12-12 상장, 개발구간 눌림 신호 0건(분배금 조정주가 없음)",
    "0262B0": "TIGER 200커버드콜액티브 — 2026-11-10 상장(18거래봉)으로 과거 검증 불가",
    "SOXL": "SOXL — 3배 레버리지(ATR 5~7%)가 실행 손절 7% 상한에 걸려 검증 표본 0건",
}

# 원신호가 이 값이면 연구 기준을 통과해도 매수로 올리지 않는다(가격 검증·데이터 문제 우선).
HOLD_SIGNALS = (
    "시세 미검증·매수 보류",
    "종가 차이 큼·매수 보류",
    "데이터 부족",
    "중장기 추세 미확인·매수 유보",
)


def _text(value):
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def _finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if pd.notna(number) and abs(number) != float("inf") else None


def latest_index_row(market_frames=None):
    """QQQ 지수 피처의 마지막 행. 없으면 빈 dict(게이트는 fail-closed)."""
    if market_frames is None:
        from providers import get_market_series_bundle
        market_frames, _diag = get_market_series_bundle(start_date=research.SAMPLE_START)
    frame = (market_frames or {}).get(INDEX_KEY)
    if frame is None or len(frame) < 200:
        return {}
    features = research.index_features(frame)
    last = features.iloc[-1]
    row = {key: _finite(last[key]) for key in features.columns if _finite(last[key]) is not None}
    row["bar_date"] = str(pd.Timestamp(frame.index[-1]).date())
    return row


def classify(frame, index_row, code=""):
    """한 종목의 최신 봉 연구 판정 → {state, label, reason, facts}.

    `frame`은 OHLCV 일봉(엔진 compute 결과도 그대로 받는다), `index_row`는
    `latest_index_row()`가 돌려준 QQQ 피처 dict다. 값이 없으면 추정하지 않고 잠근다.
    """
    code = _text(code).upper()
    if code in NO_BASELINE_TICKERS:
        reason = NO_BASELINE_TICKERS[code]
        return {"state": NO_BASELINE, "label": f"{NO_BASELINE} · {reason}",
                "reason": reason, "facts": {}}
    if frame is None or getattr(frame, "empty", True) or len(frame) < MIN_BARS:
        return {"state": NO_DATA, "label": f"{NO_DATA} · 가격 이력 부족(200일선 형성 전)",
                "reason": "가격 이력 부족", "facts": {}}
    if not index_row:
        return {"state": NO_DATA, "label": f"{NO_DATA} · QQQ 지수 조회 실패로 잠금",
                "reason": "QQQ 지수 없음", "facts": {}}
    try:
        verdict = research.classify_latest(frame, index_row, stage_name=STAGE, cohort=COHORT)
    except Exception as exc:  # 판정 실패는 통과가 아니라 잠금이다.
        return {"state": NO_DATA, "label": f"{NO_DATA} · 판정 오류({type(exc).__name__})",
                "reason": str(exc)[:120], "facts": {}}
    facts = {key: verdict.get(key) for key in
             ("close", "rsi", "ma20_gap", "volume_ratio", "idx_gap200", "idx_ret20")
             if verdict.get(key) is not None}
    if verdict.get("signal"):
        label = f"{PASSED} · {EXPECTED_WIN_TEXT}(연구)"
        return {"state": PASSED, "label": label, "reason": verdict.get("reason"), "facts": facts}
    return {"state": FAILED, "label": f"{FAILED} · {verdict.get('reason') or '연구 조건 미충족'}",
            "reason": verdict.get("reason"), "facts": facts}


def judge(frame, badge_column=None, detail_column=None):
    """나스닥 표의 배지를 연구 기준으로 다시 매긴다. 원본 frame은 건드리지 않는다.

    - 연구 기준 통과 + 매도·시세 미검증 행이 아님 → `🟢 매수(연구)`
    - 통과하지 못했는데 원신호가 🟢 매수 → 🟡 관심(사유는 판정 열)
    - 판정 열이 없는 frame(옛 세션·다른 탭) → 🟢 매수 잠금
    """
    badge_column = badge_column or signal_badge.BADGE_COLUMN
    detail_column = detail_column or signal_badge.DETAIL_COLUMN
    view = frame.copy()
    if badge_column not in view.columns:
        return view
    if STATE_COLUMN in view.columns:
        states = view[STATE_COLUMN].map(_text)
        labels = (view[JUDGE_COLUMN].map(_text) if JUDGE_COLUMN in view.columns
                  else states)
    else:
        states = pd.Series([NO_DATA] * len(view), index=view.index)
        labels = pd.Series([f"{NO_DATA} · 연구 판정 열이 없어 🟢 매수를 잠갔습니다"] * len(view),
                           index=view.index)
    raw = (view[detail_column].map(_text) if detail_column in view.columns
           else pd.Series([""] * len(view), index=view.index))
    # 종가 교차검증 2% 초과 불일치가 행에 적혀 있으면 연구 통과여도 올리지 않는다.
    quote_hold = (view["종가 교차검증"].map(_text) == quote_gate.HOLD_LABEL
                  if "종가 교차검증" in view.columns
                  else pd.Series([False] * len(view), index=view.index))
    anchor = detail_column if detail_column in view.columns else badge_column
    position = list(view.columns).index(anchor) + 1
    out_labels = []
    for idx in view.index:
        stage = view.at[idx, badge_column]
        state = states.loc[idx]
        label = labels.loc[idx] or state
        if state == PASSED:
            if stage == signal_badge.SELL:
                label = f"{PASSED} · 다만 매도 신호(🔴)가 우선"
            elif quote_hold.loc[idx] or raw.loc[idx] in HOLD_SIGNALS:
                held = quote_gate.HOLD_LABEL if quote_hold.loc[idx] else raw.loc[idx]
                label = f"{PASSED} · 다만 {held}"
                if signal_badge.stage_of(stage) == signal_badge.BUY:
                    view.at[idx, badge_column] = signal_badge.WATCH
            else:
                view.at[idx, badge_column] = BADGE
        elif stage == signal_badge.BUY:
            view.at[idx, badge_column] = signal_badge.WATCH
        out_labels.append(label)
    if JUDGE_COLUMN in view.columns:
        view[JUDGE_COLUMN] = out_labels
    else:
        view.insert(position, JUDGE_COLUMN, out_labels)
    return view


def rule_text():
    """표 위에 붙일 나스닥100 연구 기준 한 줄(70% 정예와 섞지 말라는 안내 포함)."""
    dev = STATS["development"]
    val = STATS["validation"]
    return (f"🟢 매수(연구)는 나스닥100 연구 기준({STAGE} · {EXIT_SPEC}) 통과 종목입니다. "
            f"{EXPECTED_WIN_TEXT}입니다 — 개발 {dev['win_rate_pct']}%({dev['trades']}건) · "
            f"검증 {val['win_rate_pct']}%({val['trades']}건). 검증 표본이 30건 미만이라 "
            "계속 '연구'로만 표기합니다. 코스피·코스닥의 🟢 매수 기준(ELITE-S+UPC, 70%대)과 다른 기준이며 승률 수치를 섞지 않습니다.")


def no_baseline_note_for(code):
    """코스피·코스닥 표에서도 TIGER 커버드콜 2종에 붙일 '표본 부족' 꼬리말."""
    code = _text(code).upper()
    if code in ("472150", "0262B0"):
        return " · 별도 연구 기준 없음(표본 부족)"
    return ""


def cohort_status(cohort):
    """라이브 파일에 남길 코호트별 연구 기준 상태."""
    if cohort == "TIGER_ETF":
        return {"status": NO_BASELINE, "text": NO_BASELINE_TICKERS["472150"] + " / "
                + NO_BASELINE_TICKERS["0262B0"]}
    if cohort == "SOXL":
        return {"status": NO_BASELINE, "text": NO_BASELINE_TICKERS["SOXL"]}
    if cohort == "NASDAQ100":
        return {"status": "research", "text": rule_text()}
    return {"status": "not_covered", "text": "코스피·코스닥은 B+D+E+S+ 매수 판정을 씁니다."}


def no_baseline_text(market):
    """이 시장 표에 붙일 '기준 없음' 종목 안내."""
    if market == "US":
        return ("SOXL은 표본 부족(기준 없음): 3배 레버리지(ATR 5~7%)가 실행 손절 7% 상한에 걸려 "
                "검증 표본이 0건이라 매수 기준을 만들지 않았습니다.")
    if market == "KR":
        return ("TIGER 커버드콜 ETF 2종(472150·0262B0)은 표본 부족(기준 없음): 상장 기간이 짧고"
                "(0262B0은 2026-11-10 상장) 분배금 조정주가가 없어 별도 매수 기준을 만들지 않았습니다.")
    return ""


def summary_line(states):
    """표의 연구 상태 목록 → 한 줄 요약(통과·미통과·기준없음·자료없음)."""
    counts = {PASSED: 0, FAILED: 0, NO_BASELINE: 0, NO_DATA: 0}
    for state in states:
        state = _text(state)
        if state in counts:
            counts[state] += 1
    parts = [f"통과 {counts[PASSED]}개", f"미통과 {counts[FAILED]}개"]
    if counts[NO_BASELINE]:
        parts.append(f"표본 부족 {counts[NO_BASELINE]}개")
    if counts[NO_DATA]:
        parts.append(f"자료 없음 {counts[NO_DATA]}개")
    return "이번 묶음 연구 판정: " + " · ".join(parts)
