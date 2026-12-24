"""오늘 종가 기준 B+D+E + S+ 단계별 후보 판정 (연구용).

동결된 63종목 감사(`data/bde-latest.json`)에서 단계 정의·파라미터·선택 변형을 그대로
읽어, 오늘 종가의 원신호가 A/B/B+D/C/D/B+D+E 각 단계에서 통과하는지·막히면 어떤
사유인지 기록한다. 게이트 기준은 감사 값 그대로이며 이 스크립트는 아무 기준도
낮추거나 새로 고르지 않는다.

- 시세: `providers.get_historical_prices` (FinanceDataReader → NAVER, 무료)
- 수급: `providers.get_historical_investor_flows` (NAVER 무료 API). 감사와 같은 수급
  피처(외국인·기관 5일·20일 누적, 연속 순매수)를 쓰도록 종목별 시계열을 최근 창만큼
  모아 `build_market_context`에 넘긴다. 국내 원천이 없는 미국 종목은 결측(0 아님)으로 둔다.
- 공시: `disclosures` 공개 DART 검색(무료, 키 불필요). 이 스크립트는 최근 창만
  필요하므로 2024-01-01부터 수집한다(감사는 2015-12-01부터).
- 실적: `OPENDART_API_KEY`가 있으면 OpenDART, 없으면 E단계는 판정 보류(ABSTAIN)로
  기록한다. 보류는 탈락이 아니며, 화면도 그렇게 표시한다.
- 원신호: 감사·검증(`elite_filter_audit`의 pooled_family, 2026-12-05 200종목 점검)과 같은
  **5가지 진입 패턴**(고점 돌파형·눌림목 반등형·MACD 재상승형·눌림목 균형형·MACD 균형형)의
  합집합(union)을 쓴다. 5패턴 중 하나라도 통과한 종목을 후보로 올리고, 같은 종목·같은 날에
  여러 패턴이 겹치면 한 줄로 합쳐 패턴 이름만 모두 남긴다(사용자 승인 2026-12-05).
  단일 `legacy_variant`만 보던 2026-12-03 이전 동작은 더 이상 라이브 판정에 쓰지 않는다.
- S+: `s_plus_pattern.py`(감사 `elite_filter_audit.elite_flags`와 같은 정의)로 신호일의
  60일 고점 거리·거래량 20일 평균 배수·기관 5일 순매수·RSI를 재어 행의 `elite`에 남긴다.
  표의 🟢 매수는 B+D+E를 통과하고 S+ 4조건까지 모두 참일 때만 뜨고, 결측은 미달로 본다.
- 검사 대상: 게이트(단계 정의·파라미터·기간 상수)는 감사 요약에서 그대로 읽되, 검사할
  종목은 앱 본화면과 같은 `universe.get_universe()`의 코스피 100·코스닥 100이다
  (TIGER ETF·SOXL은 기존처럼 별도 코호트). 100종목을 확인하지 못하면 30종목으로
  조용히 되돌리지 않고 멈춘다.

사용법:
  python live_screen.py                 # 오늘 종가로 전체 실행(캐시 재사용, 재실행 가능)
  python live_screen.py --limit 12      # 한 번에 처리할 종목 수 제한(시간 제한 환경)
  python live_screen.py --status
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import audit_63_fast as A
import bde_dashboard as bd
import quote_gate
import paper_portfolio
import us_research_badge
import s_plus_pattern
import snapshot_guard
import strict_json
from live_signal_ledger import update_ledger as update_live_ledger
from disclosures import disclosure_features_for_signal, get_company_disclosures
from engine import compute
from market_context import build_market_context
from providers import (get_historical_investor_flows, get_historical_prices,
                       get_market_series_bundle, verify_recent_close)
from strategy_lab import PARAMS, qualifying

SUMMARY_PATH = Path("data/bde-latest.json")
OUT_PATH = Path("data/live-candidates-latest.json")
# 실전 신호 자동 기록부(Live Signal Ledger): 매일 갱신이 오늘의 🟢 매수·🟡 관심 신호를
# 누적하고 5·10거래일 결과를 갱신하는 파일. `run(out_path=...)`을 테스트용 다른 경로로
# 부를 때는 같은 폴더의 `live-signal-ledger.json`을 써서 저장소 데이터를 건드리지 않는다.
LEDGER_PATH = Path("data/live-signal-ledger.json")
LEDGER_FILENAME = "live-signal-ledger.json"
MARKET = {"KOSPI": "KR", "KOSDAQ": "KQ", "TIGER_ETF": "KR", "SOXL": "US"}
# 시세를 확인하지 못한 사유(분해 표의 ① 데이터/시세 미확인).
DATA_ISSUE_LABELS = {
    "price_error": "시세 조회 실패",
    "no_price": "시세 없음",
    "insufficient_bars": "가격 이력 부족(연구 최소 봉 미달)",
    "stale_bar": "최신 봉 미반영",
    "stale_market_index": "시장 지수 최신 종가 미확인",
    "invalid_indicator": "종가·ATR 결측",
    "quote_blocked": "시세 교차검증 불일치",
}
WATCH_REASON_BDE = "B+D+E 미통과"
WATCH_REASON_S_PLUS = "S+ 4조건 미달"
WATCH_REASON_S_PLUS_MISSING = "S+ 판정 자료 없음"
BREAKDOWN_SUM_KEYS = ("total_symbols", "data_unavailable", "valid_symbols", "regime_risk_off",
                      "regime_blocked_raw_signal_n", "raw_signal_n", "no_signal", "watch_n",
                      "conditions_not_met", "buy_n")
# 라이브 후보 생성 대상: 앱 본화면과 같은 코스피 100·코스닥 100.
LIVE_UNIVERSE_COHORTS = ("KOSPI", "KOSDAQ")
# 라이브 원신호 = 감사 pooled_family(5패턴 합산)와 같은 진입 패턴 합집합.
# 2026-12-05 사용자 승인: 단일 legacy_variant 대신 5패턴 중 하나를 통과하면 후보로 올린다.
# 순서는 `strategy_lab.PARAMS` 정의 순서이며, 같은 종목·날에 여러 패턴이 겹치면
# 앞선 패턴을 대표(손절·목표 산정용)로 쓰고 나머지는 `patterns`에 모두 남긴다.
LIVE_PATTERN_ORDER = ("trend_breakout", "trend_pullback", "momentum_reentry",
                      "trend_pullback_balanced", "momentum_reentry_balanced")
LIVE_PATTERNS = tuple(name for name in LIVE_PATTERN_ORDER if name in PARAMS)
PATTERN_LABELS = {
    "trend_breakout": "고점 돌파형",
    "trend_pullback": "눌림목 반등형",
    "momentum_reentry": "MACD 재상승형",
    "trend_pullback_balanced": "눌림목 균형형",
    "momentum_reentry_balanced": "MACD 균형형",
}
LIVE_PATTERN_SCOPE = "5패턴 합산"
LIVE_UNIVERSE_MIN_SYMBOLS = 100
RECENT_BARS = 12
LOOKBACK = 220
DISCLOSURE_START = "2024-01-01"
FLOW_WINDOW_DAYS = 90
FLOW_WORKERS = 6
FLOW_MAX_STALE_DAYS = 0
KST = timezone(timedelta(hours=9))
# 종가 교차검증 2% 초과 불일치로 오늘 신호를 유보할 때 stages에 남기는 사유 코드.
QUOTE_HOLD_REASON = "QUOTE_MISMATCH_GT_2PCT"


def _log(message):
    print(message, flush=True)


def verify_close(code, market, bar_date, close, source):
    """종가 교차검증(보조 Yahoo 대조). 테스트에서 대체할 수 있게 한 겹 감싼다."""
    return verify_recent_close(code, market, bar_date, close, source)


def _gate_today_quotes(today, sources, market_map, verifier=None):
    """오늘 today_signals에 종가 교차검증을 붙이고, 2% 초과 불일치를 유보한다.

    - status == mismatch & difference_pct > 2.0 → 모든 단계 accepted=False,
      reason=QUOTE_HOLD_REASON, quote_blocked=True (🟢 매수·연구 배지로 올라가지 않는다).
    - 그 외(agree·2% 이하 소폭 차이·검증 불가)는 quote_check만 기록하고 신호를 유지한다.
    """
    verifier = verifier or verify_close
    cache = {}
    for row in today:
        ticker = row.get("ticker")
        if ticker not in cache:
            source = (sources.get(ticker) or {}).get("source") or ""
            market = market_map.get(row.get("cohort"), "KR")
            try:
                cache[ticker] = dict(verifier(ticker, market, row.get("signal_date"),
                                              row.get("close"), source) or {})
            except Exception as exc:
                cache[ticker] = {"status": "unverified", "difference_pct": None,
                                 "reason": f"보조 시세 확인 오류: {str(exc)[:90]}"}
        quote = cache[ticker]
        row["quote_check"] = quote
        if quote_gate.blocked(quote):
            row["quote_blocked"] = True
            for decision in (row.get("stages") or {}).values():
                if isinstance(decision, dict):
                    decision["accepted"] = False
                    decision["reason"] = QUOTE_HOLD_REASON
        else:
            row["quote_blocked"] = False
    return today


def load_config(summary_path=SUMMARY_PATH):
    summary = bd.load_summary(summary_path)
    if not summary or not summary.get("cohorts"):
        raise SystemExit("B+D+E 요약이 없습니다. 먼저 `python bde_dashboard.py <audit-63-latest.json>`를 실행하세요.")
    stage_labels = {label: stage for label, stage in (summary.get("stage_labels") or {}).items() if stage}
    config = {"stage_labels": stage_labels, "stage_order": summary.get("stage_order") or list(bd.STAGE_ORDER),
              "sample_start": (summary.get("source") or {}).get("sample_start") or "2016-01-01",
              "cohorts": {}}
    for cohort, block in summary["cohorts"].items():
        config["cohorts"][cohort] = {
            "selected_label": (block.get("selected_policy") or {}).get("label"),
            "legacy_variant": block.get("legacy_variant"),
            "stage_params": {label: (entry or {}).get("params") or {}
                             for label, entry in (block.get("stage_params") or {}).items()},
            "instruments": block.get("instruments") or [],
        }
    return config


def live_universe():
    """앱 본화면과 같은 코스피 100·코스닥 100 종목 목록을 만든다.

    `universe.get_universe()`는 시총 상위 100종목에 필수 ETF(TIGER 2종)를 덧붙이므로,
    ETF는 기존 TIGER_ETF 코호트에 그대로 두고 여기서는 빼서 코스피 일반주 100개를 쓴다.
    """
    from universe import MANDATORY_KR, get_universe
    data = get_universe(include_us=False)
    etf_codes = {code for code, _, _ in MANDATORY_KR}
    rows = {
        "KOSPI": [{"ticker": code, "name": name}
                  for code, name, _, _ in (data.get("KR") or []) if code not in etf_codes],
        "KOSDAQ": [{"ticker": code, "name": name}
                   for code, name, _, _ in (data.get("KQ") or [])],
    }
    source = {"KOSPI": data.get("KR_source"), "KOSDAQ": data.get("KQ_source"),
              "resolved_on": str(pd.Timestamp.now(tz="Asia/Seoul").date())}
    return rows, source


def apply_live_universe(config, rows=None, source=None):
    """검사 대상 종목만 코스피 100·코스닥 100으로 넓힌다.

    단계 정의·게이트 파라미터·선택 변형은 요약(`bde-latest.json`)에서 읽은 값을 그대로
    두고 종목 목록만 바꾼다. 100종목을 확보하지 못하면 기존 30종목으로 되돌리지 않고
    멈춰서, 화면이 좁은 유니버스를 100종목 결과로 오해하지 않게 한다.
    """
    if rows is None:
        rows, source = live_universe()
    for cohort in LIVE_UNIVERSE_COHORTS:
        instruments = [dict(row) for row in (rows.get(cohort) or [])]
        if len(instruments) < LIVE_UNIVERSE_MIN_SYMBOLS:
            raise SystemExit(f"{cohort} 라이브 검사 대상이 {len(instruments)}종목뿐입니다. "
                             f"코스피 100·코스닥 100({LIVE_UNIVERSE_MIN_SYMBOLS}종목)을 확인하지 "
                             "못하면 기존 30종목으로 줄이지 않고 멈춥니다.")
        config["cohorts"].setdefault(cohort, {})
        config["cohorts"][cohort]["instruments"] = instruments
    return source or {}


def _plan_levels(close, atr, variant):
    params = PARAMS.get(variant) or {"rr": 1.7, "stop_atr": 1.7}
    stop = max(close * 0.905, close - params["stop_atr"] * atr)
    stop = min(stop, close * 0.98)
    return stop, close + params["rr"] * (close - stop)


def _row(ticker, cohort, strategy, idx, x, frame, context, gap, market_ret60, disclosure,
         flow_frame=None, patterns=None):
    day = str(pd.Timestamp(x.index[idx]).date())
    row = x.iloc[idx]
    close = float(row.Close)
    atr = float(row.ATR)
    prior_high = float(x.High.iloc[idx - 20:idx].max())
    features = (context.get("features", {}).get(ticker, {}) or {}).get(day, {})
    base60 = float(frame.Close.iloc[max(0, idx - 60)])
    returns = frame.Close.astype(float).pct_change().iloc[max(0, idx - 20):idx + 1].dropna()
    record = disclosure.get(ticker) or {}
    available = bool((record.get("diagnostics") or {}).get("available") and record.get("records"))
    disclosed = disclosure_features_for_signal(record.get("records") or [], day, frame.index,
                                               available=available)
    market60 = market_ret60.get(day)
    stop, take = _plan_levels(close, atr, strategy)
    matched = list(patterns or [strategy])
    return {
        "ticker": ticker, "cohort": cohort, "strategy": strategy, "signal_date": day,
        "patterns": matched,
        "pattern_label": " · ".join(PATTERN_LABELS.get(name, name) for name in matched),
        "close": round(close, 2), "atr": round(atr, 2),
        "atr_pct": round(100 * atr / close, 2),
        "rsi": None if not np.isfinite(float(row.RSI)) else round(float(row.RSI), 2),
        "adx": None if not np.isfinite(float(row.ADX)) else round(float(row.ADX), 2),
        "ma200": round(float(row.MA200), 2),
        "stop": round(stop, 2), "take": round(take, 2),
        "risk_pct": round(100 * (close - stop) / close, 2),
        "rr_planned": (PARAMS.get(strategy) or {}).get("rr"),
        "signal_trend_200_pct": round(100 * (close / float(row.MA200) - 1), 2),
        "signal_volatility_20d_pct": round(100 * float(returns.std(ddof=0)), 4) if len(returns) else None,
        "relative_strength_60d_pct": (round(100 * (close / base60 - 1) - float(market60), 2)
                                      if market60 is not None and np.isfinite(market60) and base60 else None),
        "market_ma200_gap_pct": (round(float(gap[day]), 2) if day in gap and np.isfinite(gap[day]) else None),
        "market_regime": features.get("market_regime"),
        "disclosure_data_available": available,
        # S+ 정예 4조건(감사 elite_filter_audit.elite_flags와 같은 정의, 결측은 미달).
        "elite": s_plus_pattern.measure_frame(x, idx, flow_frame),
        **disclosed,
    }


def _stage_decisions(row, stage_order, stage_labels, stage_params):
    decisions = {}
    for label in stage_order:
        stage = stage_labels.get(label)
        if not stage:
            continue
        reason = A._stage_gate_rejection(row, stage, stage_params.get(label) or {})
        decisions[label] = {"accepted": reason is None, "reason": reason}
    return decisions


CONDITION_LABELS = {
    "close_above_ma200": "종가 > MA200",
    "pdi_above_mdi": "PDI > MDI",
    "ma200_rising_20": "MA200 20일 상승",
    "ma60_above_ma200": "MA60 > MA200",
    "atr_pct_in_range": "ATR/가격 0.6~7.5%",
    "adx_ge_18": "ADX >= 18",
    "close_within_ma20_band": "종가 <= MA20×1.08",
}


def _collect_flow_frames(frames, *, fetcher=None, workers=FLOW_WORKERS, window_days=FLOW_WINDOW_DAYS,
                         max_stale_days=FLOW_MAX_STALE_DAYS):
    """국내 종목별 외국인·기관 순매수 시계열을 최근 창만큼 모은다.

    수급 피처는 신호일까지 20거래일 누적이 필요하므로 마지막 봉 기준 `window_days`일
    전부터 요청하고, 라이브이므로 캐시가 낡았으면 마지막 게시 세션까지 새로 받는다
    (`max_stale_days=0`). 네트워크·원천 실패는 0이 아니라 결측으로 남겨 감사와 같은
    fail-open 동작을 유지하고, 무엇이 실패했는지 진단에 기록한다.
    """
    fetcher = fetcher or get_historical_investor_flows
    collected = {}
    diagnostics = {"requested": len(frames), "available": 0, "window_days": int(window_days),
                   "window_start": None, "window_end": None,
                   "source": "Naver mobile stock trend API", "errors": []}
    if not frames:
        return collected, diagnostics

    def fetch(ticker, last_bar):
        start = (pd.Timestamp(last_bar).normalize()
                 - timedelta(days=int(window_days))).date()
        frame, _source = fetcher(ticker, start_date=str(start), max_stale_days=max_stale_days)
        return pd.Timestamp(start), frame

    starts, ends = [], []
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        futures = {}
        for ticker, frame in frames.items():
            if frame is None or frame.empty:
                diagnostics["errors"].append({"ticker": ticker, "error": "no price history"})
                continue
            futures[pool.submit(fetch, ticker, pd.Timestamp(frame.index[-1]))] = ticker
        for future in as_completed(futures):
            ticker = futures[future]
            try:
                start, flow = future.result()
            except Exception as exc:
                diagnostics["errors"].append({"ticker": ticker, "error": str(exc)[:160]})
                _log(f"FLOW_FAIL {ticker} {exc}")
                continue
            if flow is None or getattr(flow, "empty", True):
                diagnostics["errors"].append({"ticker": ticker, "error": "empty flow frame"})
                _log(f"FLOW_FAIL {ticker} empty")
                continue
            collected[ticker] = flow
            diagnostics["available"] += 1
            starts.append(start)
            ends.append(pd.Timestamp(frames[ticker].index[-1]))
    if starts:
        diagnostics["window_start"] = str(min(starts).date())
        diagnostics["window_end"] = str(max(ends).date())
    _log("FLOW " + json.dumps({k: v for k, v in diagnostics.items() if k != "errors"},
                              ensure_ascii=False))
    return collected, diagnostics


def _flow_fill(stats):
    return [float(v) for v in stats if isinstance(v, (int, float)) and np.isfinite(float(v))]


def _cohort_diagnostics(frames, context, gap, bar_date):
    """원신호가 왜 0건인지 설명할 시장·조건 진단(게이트와 별개)."""
    market = (context.get("market_rows") or {}).get(bar_date) or {}
    failures = {label: 0 for label in CONDITION_LABELS.values()}
    near = []
    checked = 0
    for ticker, frame in frames.items():
        x = compute(frame)
        if len(x) < LOOKBACK + 2 or str(pd.Timestamp(x.index[-1]).date()) != bar_date:
            continue
        checked += 1
        row = x.iloc[-1]
        close, atr = float(row.Close), float(row.ATR)
        values = {
            "close_above_ma200": bool(close > float(row.MA200)),
            "pdi_above_mdi": bool(float(row.PDI) > float(row.MDI)),
            "ma200_rising_20": bool(row.MA200_UP20),
            "ma60_above_ma200": bool(float(row.MA60) > float(row.MA200)),
            "atr_pct_in_range": bool(0.006 <= atr / close <= 0.075),
            "adx_ge_18": bool(float(row.ADX) >= 18),
            "close_within_ma20_band": bool(close <= float(row.MA20) * 1.08),
        }
        for key, passed in values.items():
            if not passed:
                failures[CONDITION_LABELS[key]] += 1
        if all(values.values()):
            prior_high = float(x.High.iloc[-21:-1].max()) if len(x) > 21 else None
            near.append({"ticker": ticker, "close": round(close, 2),
                         "breakout_pct": round(100 * (close / prior_high - 1), 2) if prior_high else None,
                         "rsi": round(float(row.RSI), 1), "adx": round(float(row.ADX), 1),
                         "volume_ratio": (round(float(row.Volume) / float(row.VOL20), 2)
                                          if np.isfinite(float(row.VOL20)) and float(row.VOL20) > 0 else None)})
    flow_fill = _flow_fill((((context.get("features") or {}).get(ticker) or {}).get(bar_date) or {}).get("flow_data_available")
                           for ticker in frames)
    return {"symbols_checked": checked,
            "market_regime": (context.get("regime_by_date") or {}).get(bar_date),
            "flow_data_available_mean": round(float(np.mean(flow_fill)), 3) if flow_fill else None,
            "market_index_ma200_gap_pct": _num(market.get("market_index_ma200_gap_pct")),
            "market_volatility_ratio": _num(market.get("market_volatility_ratio")),
            "vix_expanding_percentile": _num(market.get("vix_expanding_percentile")),
            "usdkrw_20d_change_pct": _num(market.get("usdkrw_change_20d_pct")),
            "cohort_proxy_ma200_gap_pct": _num(gap.get(bar_date)),
            "condition_failures": failures,
            "near_misses": sorted(near, key=lambda r: r["ticker"])[:5]}


def _num(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return round(value, 2) if np.isfinite(value) else None


def _cohort_breakdown(cohort, *, total_symbols, data_issues, today, bar_date, market_regime):
    """한 코호트가 왜 🟢 매수 0건(또는 N건)인지 단계별로 쪼갠다.

    단계는 서로 겹치지 않고 합이 전체 스캔 종목 수와 같다.
      전체 = ① 데이터/시세 미확인 + ② RISK_OFF 보류 + ③ 진입·매수 조건 미달 + ④ 🟢 매수
      ③ = 5패턴 원신호 없음 + (그중 🟡 관심: 원신호는 났지만 B+D+E·S+를 못 넘음)
    게이트 기준은 하나도 바꾸지 않고, 이미 내려진 판정(오늘 원신호 행의 stages·elite)을 그대로 센다.
    """
    issues = dict(data_issues or {})
    today = list(today or [])
    for row in today:
        if row.get("quote_blocked") and row.get("ticker"):
            issues[row["ticker"]] = "quote_blocked"
    today = [row for row in today if not row.get("quote_blocked")]
    reasons = {key: 0 for key in DATA_ISSUE_LABELS}
    for reason in issues.values():
        reasons[reason] = reasons.get(reason, 0) + 1
    data_unavailable = len(issues)
    total = int(total_symbols or 0)
    valid = max(0, total - data_unavailable)
    today = list(today or [])
    risk_off = str(market_regime) == "RISK_OFF"
    regime_blocked = valid if risk_off else 0
    regime_blocked_raw = len(today) if risk_off else 0
    raw_n = 0 if risk_off else len(today)
    buy = watch = 0
    watch_breakdown = {WATCH_REASON_BDE: 0, WATCH_REASON_S_PLUS: 0, WATCH_REASON_S_PLUS_MISSING: 0}
    watch_detail = {}
    for row in ([] if risk_off else today):
        stages = row.get("stages") or {}
        bde = stages.get("B+D+E") or {}
        elite = row.get("elite")
        if (bde.get("accepted") is True and isinstance(elite, dict)
                and elite.get("s_plus") is True):
            buy += 1
            continue
        watch += 1
        if bde.get("accepted") is not True:
            key = WATCH_REASON_BDE
            detail = bde.get("reason") or "STAGE_NOT_EVALUATED"
        elif not isinstance(elite, dict):
            key = WATCH_REASON_S_PLUS_MISSING
            detail = s_plus_pattern.MISSING_TEXT
        else:
            key = WATCH_REASON_S_PLUS
            detail = s_plus_pattern.failed_text(elite) or "S+ 조건 미달"
        watch_breakdown[key] = watch_breakdown.get(key, 0) + 1
        watch_detail[detail] = watch_detail.get(detail, 0) + 1
    no_signal = 0 if risk_off else max(0, valid - raw_n)
    return {
        "cohort": cohort,
        "bar_date": bar_date,
        "market_regime": market_regime,
        "total_symbols": total,
        "data_unavailable": data_unavailable,
        "data_unavailable_reasons": {DATA_ISSUE_LABELS.get(key, f"기타 자료 미확인 ({key})"): count
                                     for key, count in reasons.items() if count},
        "valid_symbols": valid,
        "regime_risk_off": regime_blocked,
        "regime_blocked_raw_signal_n": regime_blocked_raw,
        "raw_signal_n": raw_n,
        "no_signal": no_signal,
        "watch_n": watch,
        "watch_breakdown": watch_breakdown,
        "watch_reasons_detail": watch_detail,
        "conditions_not_met": no_signal + watch,
        "buy_n": buy,
    }


def _screening_breakdown(cohort_blocks, bar_date, generated_at_kst=None):
    """코호트별 분해를 합쳐 전체(코스피+코스닥+TIGER ETF+SOXL) 분해를 만든다."""
    by_cohort = {}
    for cohort, block in (cohort_blocks or {}).items():
        if not isinstance(block, dict):
            continue
        if "rows" in block or "today_signals" in block:
            cohort_bar = block.get("signal_bar_date") or block.get("bar_date")
            today = block.get("today_signals")
            if today is None:
                today = [row for row in block.get("rows") or []
                         if row.get("signal_date") == cohort_bar]
            by_cohort[cohort] = _cohort_breakdown(
                cohort,
                total_symbols=block.get("total_symbols", block.get("symbols") or 0),
                data_issues=block.get("data_issues") or {},
                today=today,
                bar_date=cohort_bar,
                market_regime=(block.get("diagnostics") or {}).get("market_regime"))
        else:
            by_cohort[cohort] = _cohort_breakdown(
                cohort, total_symbols=block.get("total_symbols", block.get("symbols") or 0),
                data_issues=block.get("data_issues") or {}, today=[],
                bar_date=None, market_regime=None)
    overall = {"bar_date": bar_date, "generated_at_kst": generated_at_kst}
    for key in BREAKDOWN_SUM_KEYS:
        overall[key] = sum(int(entry.get(key) or 0) for entry in by_cohort.values())
    for key in ("data_unavailable_reasons", "watch_breakdown", "watch_reasons_detail"):
        merged = {}
        for entry in by_cohort.values():
            for name, count in (entry.get(key) or {}).items():
                merged[name] = merged.get(name, 0) + int(count or 0)
        overall[key] = merged
    overall["by_cohort"] = by_cohort
    overall["note"] = ("전체 = ① 데이터/시세 미확인 + ② RISK_OFF 보류 + ③ 진입·매수 조건 미달"
                       "(원신호 없음 + 그중 🟡 관심) + ④ 🟢 매수. 게이트 기준은 감사와 같습니다.")
    return overall


def _earnings_block(tickers, signal_days):
    """OpenDART 키가 있을 때만 실적 피처를 붙인다. 없으면 전부 보류(ABSTAIN)로 기록."""
    from opendart import earnings_features_for_signal, get_company_financials
    key_present = bool(os.environ.get("OPENDART_API_KEY", "").strip())
    features = {}
    diagnostics = {"key_present": key_present, "requested": len(tickers), "available": 0,
                   "errors": [], "mode": "opendart" if key_present else "abstain_no_api_key"}
    if not key_present:
        for ticker in tickers:
            for day in signal_days.get(ticker, []):
                features[(ticker, day)] = earnings_features_for_signal([], day, corp_code=None,
                                                                       abstain=True)
        return features, diagnostics
    for ticker in tickers:
        try:
            record = get_company_financials(ticker, start_year=2021, end_year=datetime.now(KST).year)
        except Exception as exc:
            diagnostics["errors"].append({"ticker": ticker, "error": str(exc)[:160]})
            record = {"records": [], "diagnostics": {}}
        records = record.get("records") or []
        if records:
            diagnostics["available"] += 1
        for day in signal_days.get(ticker, []):
            features[(ticker, day)] = earnings_features_for_signal(
                records, day, corp_code=(record.get("diagnostics") or {}).get("corp_code"),
                abstain=False)
    return features, diagnostics


def _us_research_block(tickers, frames, sources, price_errors, index_row, limit=None,
                       start_date="2016-01-01", expected_last=None):
    """나스닥100 연구 기준(`us_research_badge`)으로 오늘 종목별 판정을 만든다.

    시세는 B+D+E 코호트와 같은 공급처(`get_historical_prices`)를 쓰고, 새로 받은
    종목은 `sources`·`price_errors`에 남긴다. 판정 함수는 `us_etf_elite_audit.classify_latest`
    하나뿐이며 여기서 기준을 다시 계산하지 않는다.
    """
    index_ok=bool(index_row and (expected_last is None or index_row.get("bar_date")==expected_last))
    if not index_ok and expected_last is None:
        return {"status": "NO_INDEX", "index_ticker": us_research_badge.INDEX_KEY,
                "note": "QQQ 지수 국면을 불러오지 못해 연구 판정을 잠갔습니다.", "verdicts": []}
    # In the live exact-session path, still collect stock prices even if the
    # market index is unavailable; never present these as evaluated verdicts.
    verdicts, missing, loaded = [], [], 0
    price_checked=0
    for ticker in tickers:
        frame = frames.get(ticker)
        if frame is None:
            if limit is not None and loaded >= limit:
                missing.append({"ticker": ticker, "reason": "limit"})
                continue
            try:
                frame, source = get_historical_prices(ticker, "US", start_date=start_date,
                                                      min_bars=1 if expected_last else 250, expected_last=expected_last)
                frames[ticker] = frame
                sources[ticker] = {"source": source, "last": str(frame.index[-1].date()),
                                   "bars": int(len(frame))}
                loaded += 1
                _log(f"PRICE {us_research_badge.COHORT} {ticker} {source} "
                     f"last={frame.index[-1].date()} bars={len(frame)}")
            except Exception as exc:
                price_errors[ticker] = str(exc)[:200]
                missing.append({"ticker": ticker, "reason": str(exc)[:120]})
                _log(f"PRICE_FAIL {us_research_badge.COHORT} {ticker} {exc}")
                continue
        if expected_last is not None and str(pd.Timestamp(frame.index[-1]).date()) != expected_last:
            missing.append({"ticker":ticker,"reason":"최신 확정 일봉 미확인","category":"stale_bar"})
            continue
        price_checked+=1
        if len(frame)<250:
            missing.append({"ticker":ticker,"reason":f"최신 일봉 확인, 가격 이력 {len(frame)}/250봉",
                            "category":"insufficient_bars"})
            continue
        if not index_ok:
            continue
        result = us_research_badge.classify(frame, index_row, ticker)
        verdicts.append({"ticker": ticker, "state": result["state"], "label": result["label"],
                         "signal_date": str(pd.Timestamp(frame.index[-1]).date()),
                         **{k: (None if isinstance(v, float) and not np.isfinite(v) else v)
                            for k, v in (result.get("facts") or {}).items()}})
    counts = {}
    for verdict in verdicts:
        counts[verdict["state"]] = counts.get(verdict["state"], 0) + 1
    return {"status": "ok" if index_ok else "NO_INDEX", "cohort": us_research_badge.COHORT,
            "price_checked":price_checked,"price_target":len(tickers),
            "stage": us_research_badge.STAGE, "exit_spec": us_research_badge.EXIT_SPEC,
            "index_ticker": us_research_badge.INDEX_KEY,
            "index": {k: v for k, v in (index_row or {}).items()} if index_ok else {},
            "counts": counts, "verdicts": sorted(verdicts, key=lambda v: v["ticker"]),
            "missing": missing, "note": us_research_badge.rule_text() if index_ok else "QQQ 지수 최신 종가 미확인: 종목 가격만 수집, 연구 판정 보류"}


def _general_flow_at(price_frame, flow_frame):
    """Convert exact last 20 price sessions into engine's manual aggregate."""
    if flow_frame is None or len(price_frame)<20:return None
    required=["foreign_net_shares","institution_net_shares"]
    if not all(c in flow_frame for c in required):return None
    try:
        days=pd.DatetimeIndex(price_frame.index[-20:]).tz_localize(None).normalize()
        flow=flow_frame[required].copy()
        flow.index=pd.DatetimeIndex(flow.index).tz_localize(None).normalize()
        flow=flow[~flow.index.duplicated(keep="last")].reindex(days)
        flow=flow.apply(pd.to_numeric,errors="coerce")
        if flow.shape!=(20,2) or not np.isfinite(flow.to_numpy()).all():return None
        return {"date":str(days[-1].date()),"source":"NAVER daily flow, aligned 20 sessions",
                **{k:{"5일":float(flow[c].tail(5).sum()),"20일":float(flow[c].sum())}
                   for k,c in [("외국인",required[0]),("기관",required[1])]}}
    except Exception:return None


def _general_watch_and_paper(output, frames, flow_frames, sources, expected_dates,
                             tickers_by_cohort, names, macro, scan_now, *,
                             verifier=None, eval_fn=None, regime_fn=None,
                             nasdaq_tickers=None, verification_budget_sec=300):
    """Separate general WATCH research, and extend only the paper input copy.

    Use the manual engine and badge pipeline, but the verified batch closes and
    dated batch investor flows. Do not claim that provider values or the manual
    analysis cache are identical. No research stats or live ledger are mutated.
    """
    import copy
    import signal_badge
    import elite_badge
    from engine import evaluate
    from market_context import _macro_feature_row
    from universe import NASDAQ_SNAPSHOT
    verifier=verifier or verify_close
    eval_fn=eval_fn or evaluate
    regime_fn=regime_fn or _macro_feature_row
    started=time.monotonic()
    elite=elite_badge.snapshot(output,now=scan_now)
    existing=output.get("cohorts") or {}
    research=output.get("us_research") or {}
    research_map={r.get("ticker"):r for r in research.get("verdicts") or [] if isinstance(r,dict)}
    stocks={c:list(dict.fromkeys(v)) for c,v in tickers_by_cohort.items()}
    if research:
        stocks["US"]=[t for t in dict.fromkeys(NASDAQ_SNAPSHOT if nasdaq_tickers is None else nasdaq_tickers) if t!="SOXL"]
    paper={"cohorts":copy.deepcopy(existing)}
    groups={}
    elite_buy_keys=set()
    elite_watch_keys=set()
    # These sets mirror the existing research dashboard's raw-screen breakdown.
    # Separate from the stricter paper eligibility test.
    for cohort,block in existing.items():
        day=block.get("signal_bar_date")
        regime=(block.get("diagnostics") or {}).get("market_regime")
        if not day or regime in (None,"RISK_OFF"):continue
        for row in block.get("today_signals") or []:
            if row.get("signal_date")!=day or row.get("quote_blocked") or not row.get("ticker"):continue
            key=(cohort,row["ticker"],day)
            if ((row.get("stages") or {}).get("B+D+E") or {}).get("accepted") is True and (row.get("elite") or {}).get("s_plus") is True:
                elite_buy_keys.add(key)
            else:elite_watch_keys.add(key)

    for cohort,tickers in stocks.items():
        market=MARKET.get(cohort,"US")
        block=existing.get(cohort) or {}
        day=expected_dates.get("NASDAQ100" if cohort=="US" else cohort)
        diag=block.get("diagnostics") or {}
        if cohort=="US":
            try:regime=regime_fn(pd.Timestamp(day),"US",macro).get("market_regime") if day else None
            except Exception:regime=None
            date_ok=bool(day and (research.get("index") or {}).get("bar_date")==day)
        else:
            regime=diag.get("market_regime")
            date_ok=bool(day and block.get("signal_bar_date")==day)
        group={"signal_date":day,"regime":regime,"total":len(tickers),"checked":0,"rows":[],
               "failed":[],"quote_excluded":0,"verification_requests":0,"quote_budget_excluded":0,
               "status":"unavailable","count":None,"paper_eligible_count":None,"paper_added_count":0,
               "paper_pending_count":0}
        groups[cohort]=group
        if not date_ok:
            group["reason"]="최신 판정 기준일 미확인"
            continue
        original={r["ticker"]:r for r in block.get("today_signals") or [] if r.get("ticker") and r.get("signal_date")==day}
        start=pd.Timestamp(scan_now.tz_convert("UTC").date())-pd.Timedelta(days=850)
        candidates=[]
        for ticker in tickers:
            try:
                frame=frames.get(ticker)
                origin=sources.get(ticker) or {}
                if frame is None or frame.empty or str(pd.Timestamp(frame.index[-1]).date())!=day or origin.get("last")!=day:
                    raise ValueError("최신 검증 시세 없음")
                mask=pd.DatetimeIndex(frame.index).tz_localize(None).normalize()>=start
                x=compute(frame.loc[mask])
                if len(x)<200:raise ValueError("가격 이력 부족")
                flow=_general_flow_at(x,flow_frames.get(ticker)) if market in ("KR","KQ") else None
                result=eval_fn(x,market=market,flow=flow)
                if result.get("date")!=day or result.get("signal")=="데이터 부족":raise ValueError("일반 판정 자료 부족")
                price=float(result["price"])
                if not math.isfinite(price) or price<=0:
                    raise ValueError("종가 이상")
                group["checked"]+=1
                raw_stage=signal_badge.stage_of(result.get("signal"))
                rs=research_map.get(ticker) if cohort=="US" else None
                research_state=(rs or {}).get("state") if (rs or {}).get("signal_date")==day else us_research_badge.NO_DATA
                if cohort=="SOXL":research_state=us_research_badge.NO_BASELINE
                if raw_stage not in (signal_badge.BUY,signal_badge.WATCH) and research_state!=us_research_badge.PASSED:
                    continue
                prior=original.get(ticker) or {}
                cached=prior.get("quote_check") if prior.get("signal_date")==day and prior.get("close")==price else None
                if isinstance(cached,dict) and cached:
                    qc=cached
                elif time.monotonic()-started>=verification_budget_sec:
                    group["quote_budget_excluded"]+=1
                    qc={"status":"unverified","reason":"일반 관심 추가 교차검증 시간 한도 초과"}
                else:
                    group["verification_requests"]+=1
                    try:qc=verifier(ticker,market,day,price,origin.get("source") or "") or {}
                    except Exception:qc={"status":"unverified","reason":"보조 시세 확인 오류"}
                gate=quote_gate.classify(qc)
                # An audited raw row keeps precedence even when a different
                # general input happens to pass verification. An originally
                # blocked row can't be promoted by reclassifying a copy.
                prior_blocked=bool(prior and (prior.get("quote_blocked") or
                                   quote_gate.classify(prior.get("quote_check")) not in (quote_gate.PASS,quote_gate.WARN)
                                   or prior.get("market_regime")=="RISK_OFF"))
                allowed=bool(not prior_blocked and regime in ("NEUTRAL","RISK_ON") and gate in (quote_gate.PASS,quote_gate.WARN))
                pending=bool(not prior and regime in ("NEUTRAL","RISK_ON") and gate==quote_gate.UNVERIFIED)
                if gate not in (quote_gate.PASS,quote_gate.WARN):group["quote_excluded"]+=1
                quote_gate.apply_to_result(result,qc)
                item={"코드":ticker,"매매 판단":result.get("signal"),"종가 교차검증":quote_gate.label(qc),
                      us_research_badge.STATE_COLUMN:research_state,
                      us_research_badge.JUDGE_COLUMN:(rs or {}).get("label") or research_state}
                row={"ticker":ticker,"cohort":cohort,"name":names.get(ticker) or ticker,"signal_date":day,
                     "close":price,"strategy":"general_watch","signal_origin":"general_watch",
                     "general_signal":result.get("signal"),"reason":result.get("entry_reason") or result.get("signal"),
                     "general_kind":"raw_watch" if raw_stage==signal_badge.WATCH else "demoted_buy",
                     "flow_date":(flow or {}).get("date"),"flow_source":(flow or {}).get("source"),
                     "market_regime":regime,"quote_check":qc,"quote_blocked":gate not in (quote_gate.PASS,quote_gate.WARN),
                     "paper_eligible":allowed,"paper_pending_verify":pending,"paper_block_reason":"정예 원신호 검증 보류" if prior_blocked else None,"stages":{},"elite":{}}
                candidates.append((item,row))
            except Exception as exc:
                group["failed"].append({"ticker":ticker,"reason":str(exc)[:120]})
        # Use the actual display classifiers once per market, not a new rule.
        if candidates:
            raw_view=signal_badge.badge_frame(pd.DataFrame([item for item,_ in candidates]))
            view=elite_badge.judge(raw_view,elite,market)
            for (item,row),label in zip(candidates,view["매매 판단"]):
                if signal_badge.stage_of(label)==signal_badge.WATCH:
                    group["rows"].append(row)
        if group["checked"]:
            group["count"]=len(group["rows"])
            group["paper_eligible_count"]=sum(r["paper_eligible"] for r in group["rows"])
            group["status"]="ok" if group["checked"]==group["total"] and not group["failed"] and not group["quote_budget_excluded"] else "partial"
        # The paper copy retains original elite rows (BUY or WATCH) and appends
        # distinct verified general WATCH and unverified rows for a pre-open
        # retry. Pending rows cannot be executed until exact-day verification passes. Never convert US
        # research passes to fabricated B+D+E/S+ approvals.
        pb=paper["cohorts"].get(cohort)
        if pb is None:
            pb={"symbols":len(tickers),"signal_bar_date":day,"diagnostics":{"market_regime":regime},"today_signals":[]}
            paper["cohorts"][cohort]=pb
        rows=list(pb.get("today_signals") or [])
        keys={(r.get("ticker"),r.get("signal_date")) for r in rows}
        for r in group["rows"]:
            key=(r["ticker"],r["signal_date"])
            if (r["paper_eligible"] or r.get("paper_pending_verify")) and key not in keys:
                rows.append(copy.deepcopy(r))
                keys.add(key)
                if r["paper_eligible"]:group["paper_added_count"]+=1
                else:group["paper_pending_count"]+=1
        pb["today_signals"]=rows

    checked=sum(g["checked"] for g in groups.values())
    total=sum(g["total"] for g in groups.values())
    general_keys={(r["cohort"],r["ticker"],r["signal_date"]) for g in groups.values() for r in g["rows"]}
    general_only=general_keys-elite_buy_keys-elite_watch_keys
    union=(general_keys|elite_watch_keys)-elite_buy_keys
    state="ok" if total and checked==total and all(g["status"]=="ok" for g in groups.values()) else "partial" if checked else "unavailable"
    general={"status":state,"count":len(general_keys) if checked else None,
             "general_only_count":len(general_only) if checked else None,
             "combined_watch_count":len(union) if checked else None,
             "checked":checked,"total":total,"groups":groups,
             "paper_added_count":sum(g["paper_added_count"] for g in groups.values()),
             "paper_pending_count":sum(g["paper_pending_count"] for g in groups.values()),
             "quote_budget_excluded":sum(g["quote_budget_excluded"] for g in groups.values()),
             "elapsed_sec":round(time.monotonic()-started,2),
             "note":"일반 표의 엔진·배지 기준을 자동 배치 자료에 적용한 별도 관심 결과입니다. 시세 및 수급 원천·시각은 수동 분석과 다를 수 있습니다. 정예 연구와 실전 신호 기록부에는 합산하지 않습니다."}
    return general,paper


def default_ledger_path(out_path=OUT_PATH):
    """후보 파일 경로 옆의 기록부 파일 경로. 기본 경로일 때만 저장소의 `data/`를 쓴다."""
    target = Path(out_path)
    if target == OUT_PATH:
        return LEDGER_PATH
    return target.parent / LEDGER_FILENAME


def run(limit=None, summary_path=SUMMARY_PATH, out_path=OUT_PATH, recent_bars=RECENT_BARS,
        us_research=False, ledger_path=None):
    config = load_config(summary_path)
    universe_source = apply_live_universe(config)
    _log("UNIVERSE " + json.dumps({c: len(config["cohorts"].get(c, {}).get("instruments") or [])
                                    for c in config["cohorts"]}, ensure_ascii=False))
    cohorts = {name: block for name, block in config["cohorts"].items() if block.get("instruments")}
    tickers_by_cohort = {name: [row["ticker"] for row in block["instruments"]]
                         for name, block in cohorts.items()}
    names = {row["ticker"]: row.get("name") for block in cohorts.values() for row in block["instruments"]}
    _log("MACRO FETCH")
    scan_now = paper_portfolio._asof()
    # In production the exchange calendar, not the price feed itself, defines the required close.
    # Historical fixture/research exports keep their supplied dates.
    production = Path(out_path).resolve() == OUT_PATH.resolve() and limit is None
    # The complete live dashboard always covers all three markets, including
    # Nasdaq-100. Research exports may opt out as before.
    us_research=bool(us_research or production)
    nasdaq_symbols=[]
    if production:
        from market_sessions import latest_closed_session
        expected_dates = {c: latest_closed_session(c,scan_now) for c in cohorts}
        us_date=latest_closed_session("US",scan_now)
        kr_date=latest_closed_session("KOSPI",scan_now)
        if us_research:
            expected_dates["NASDAQ100"] = us_date
        macro,macro_diag=get_market_series_bundle(start_date="2016-01-01",force_refresh=True,
            expected_sessions={"KOSPI":kr_date,"KOSDAQ":kr_date,"QQQ":us_date,"SOX":us_date,
                "SP500":us_date,"VIX":us_date})
    else:
        macro,macro_diag=get_market_series_bundle(start_date="2016-01-01",force_refresh=True)
        expected_dates = {c: (paper_portfolio._market_dates(macro,c,scan_now) or [None])[-1] for c in cohorts}
    frames, sources, price_errors = {}, {}, {}
    processed = 0
    for cohort, tickers in tickers_by_cohort.items():
        for ticker in tickers:
            if limit is not None and processed >= limit and ticker not in frames:
                continue
            try:
                frame, source = get_historical_prices(ticker, MARKET[cohort],
                                                      start_date=config["sample_start"],
                                                      min_bars=1 if production else (1 if ticker == "0262B0" else 250),
                                                      expected_last=expected_dates.get(cohort))
                frames[ticker] = frame
                sources[ticker] = {"source": source, "last": str(frame.index[-1].date()),
                                   "bars": int(len(frame))}
                processed += 1
                _log(f"PRICE {cohort} {ticker} {source} last={frame.index[-1].date()} bars={len(frame)}")
            except Exception as exc:
                price_errors[ticker] = str(exc)[:200]
                _log(f"PRICE_FAIL {cohort} {ticker} {exc}")
    # Revisit only failed symbols after the normal pass, to recover transient outages.
    retry_recovered = []
    if production:
        for cohort, tickers in tickers_by_cohort.items():
            for ticker in tickers:
                if ticker not in price_errors:
                    continue
                try:
                    frame, source = get_historical_prices(ticker, MARKET[cohort],
                        start_date=config["sample_start"], min_bars=1,
                        expected_last=expected_dates[cohort])
                    frames[ticker]=frame
                    sources[ticker]={"source":source,"last":str(frame.index[-1].date()),"bars":int(len(frame))}
                    price_errors.pop(ticker,None)
                    retry_recovered.append(ticker)
                    _log(f"PRICE_RECOVERED {cohort} {ticker}")
                except Exception as exc:
                    price_errors[ticker]=str(exc)[:200]
    # Persist only the validated, same-session SOXL close for the independent live card.
    if production and "SOXL" in frames and "SOXL" in sources:
        soxl_frame=frames["SOXL"]
        soxl_day=str(soxl_frame.index[-1].date())
        soxl_close=float(soxl_frame["Close"].iloc[-1])
        if soxl_day==expected_dates.get("SOXL") and math.isfinite(soxl_close) and soxl_close>0:
            sources["SOXL"]["close"]=soxl_close
    stale_index = {}
    if production:
        for cohort in cohorts:
            ds=paper_portfolio._market_dates(macro,cohort,scan_now)
            if not ds or ds[-1]!=expected_dates[cohort]:
                stale_index[cohort]={"expected":expected_dates[cohort],"actual":ds[-1] if ds else None}
    korean = [t for c in ("KOSPI", "KOSDAQ") if c in tickers_by_cohort
              for t in tickers_by_cohort[c] if t in frames]

    _log("FLOW FETCH")
    flow_frames, flow_diag = _collect_flow_frames({t: frames[t] for t in korean})
    us_flow_tickers = [t for cohort in ("SOXL", "US") if cohort in tickers_by_cohort
                       for t in tickers_by_cohort[cohort] if t in frames]
    if us_flow_tickers:
        flow_diag["not_applicable"] = {
            t: "미국 상장 종목이라 국내 외국인·기관 수급 원천이 없습니다." for t in us_flow_tickers}
    etf_flow_tickers = [t for t in tickers_by_cohort.get("TIGER_ETF", []) if t in frames]
    if etf_flow_tickers:
        flow_diag.setdefault("not_applicable", {}).update(
            {t: "ETF는 공개 투자자별 수급 집계 대상이 아님(감사 수집 대상에서도 제외)."
             for t in etf_flow_tickers})

    # 1단계: 원신호(진입 패턴) 후보만 골라 둔다. 200종목을 매일 검사하면서 공시·실적을
    # 모든 종목에 대해 받아오면 DART 요청이 200배가 되므로, 게이트 입력이 필요한
    # 신호 후보 종목만 2단계에서 조회한다. 판정 기준·값은 행마다 동일하다.
    signal_days = {}
    cohort_candidates = {}
    for cohort, tickers in tickers_by_cohort.items():
        present = [t for t in tickers if t in frames]
        data_issues = {}
        for ticker in tickers:
            if ticker not in frames:
                data_issues[ticker] = "price_error" if ticker in price_errors else "no_price"
        if cohort in stale_index:
            cohort_candidates[cohort] = {"status":"STALE_MARKET_INDEX","symbols":len(present),
                "total_symbols":len(tickers),"data_issues":{t:"stale_market_index" for t in tickers},
                "signal_bar_date":None}
            continue
        if not present:
            cohort_candidates[cohort] = {"status": "NO_PRICE_DATA", "symbols": 0,
                                         "total_symbols": len(tickers),
                                         "data_issues": data_issues}
            continue
        cframes = {t: frames[t] for t in present}
        variant = cohorts[cohort].get("legacy_variant")
        patterns = LIVE_PATTERNS or tuple(PARAMS)
        candidates = []
        computed_frames = {}
        last_dates = {}
        for ticker, frame in cframes.items():
            x = compute(frame)
            if len(x) < max(LOOKBACK + 2,250 if ticker!="0262B0" else 1):
                data_issues[ticker] = "insufficient_bars"
                continue
            computed_frames[ticker] = x
            last_dates[ticker] = str(pd.Timestamp(x.index[len(x) - 1]).date())
        bar_date = max(last_dates.values()) if last_dates else None
        for ticker, x in computed_frames.items():
            last = len(x) - 1
            if last_dates[ticker] != bar_date:
                data_issues[ticker] = "stale_bar"
                continue
            last_row = x.iloc[last]
            if not (np.isfinite(float(last_row.Close)) and np.isfinite(float(last_row.ATR))
                    and float(last_row.ATR) > 0):
                data_issues[ticker] = "invalid_indicator"
                continue
            start = max(LOOKBACK, last - recent_bars + 1)
            days = [str(pd.Timestamp(x.index[i]).date()) for i in range(start, last + 1)]
            ticker_candidates = []
            for i in range(start, last + 1):
                row, prev = x.iloc[i], x.iloc[i - 1]
                if not (np.isfinite(float(row.Close)) and np.isfinite(float(row.ATR)) and float(row.ATR) > 0):
                    continue
                prior_high = float(x.High.iloc[i - 20:i].max())
                matched = []
                for strategy in patterns:
                    try:
                        if not qualifying(row, prev, MARKET[cohort], strategy, prior_high):
                            continue
                    except Exception:
                        continue
                    matched.append(strategy)
                if not matched:
                    continue
                # 같은 종목·같은 날의 패턴들은 한 건으로 합친다(종목 단위 판정).
                # 손절·목표는 대표 패턴(첫 번째)의 params로만 계산한다.
                ticker_candidates.append({"ticker": ticker, "cohort": cohort,
                                          "strategy": matched[0], "patterns": matched, "idx": i})
            if ticker_candidates:
                signal_days[ticker] = days
                candidates.extend(ticker_candidates)
        cohort_candidates[cohort] = {"symbols": len(cframes), "cframes": cframes,
                                     "candidates": candidates, "variant": variant,
                                     "patterns": list(patterns),
                                     "bar_date": bar_date,
                                     "total_symbols": len(tickers),
                                     "data_issues": data_issues}

    # 2단계: 신호 후보가 나온 국내 종목만 공시를 조회한다.
    disclosure_tickers = sorted({c["ticker"] for cohort in ("KOSPI", "KOSDAQ")
                                 for c in (cohort_candidates.get(cohort) or {}).get("candidates", [])})
    disclosure, disclosure_diag = {}, {"requested": len(disclosure_tickers), "available": 0,
                                       "scope": "신호 후보 종목만 조회", "errors": []}
    for ticker in disclosure_tickers:
        try:
            record = get_company_disclosures(ticker, names.get(ticker) or ticker,
                                             start_date=DISCLOSURE_START)
            disclosure[ticker] = record
            if record.get("records"):
                disclosure_diag["available"] += 1
        except Exception as exc:
            disclosure_diag["errors"].append({"ticker": ticker, "error": str(exc)[:160]})
            _log(f"DISC_FAIL {ticker} {exc}")
    _log(f"DISC {json.dumps({k: v for k, v in disclosure_diag.items() if k != 'errors'}, ensure_ascii=False)}")

    # 3단계: 후보 행을 판정 행으로 만든다(게이트 파라미터는 감사 요약 그대로).
    cohort_rows = {}
    for cohort, block in cohort_candidates.items():
        if "candidates" not in block:
            cohort_rows[cohort] = block
            continue
        cframes = block["cframes"]
        cohort_flows = {t: flow_frames[t] for t in cframes if t in flow_frames}
        context = build_market_context(cframes, macro, cohort, cohort_flows)
        breadth, gap, market_ret60 = A._make_cohort_context(cframes)
        rows = []
        computed = {}
        for candidate in block["candidates"]:
            ticker, i = candidate["ticker"], candidate["idx"]
            if ticker not in computed:
                computed[ticker] = compute(cframes[ticker])
            try:
                rows.append(_row(ticker, cohort, candidate["strategy"], i, computed[ticker],
                                 cframes[ticker], context, gap, market_ret60, disclosure,
                                 flow_frame=flow_frames.get(ticker),
                                 patterns=candidate.get("patterns")))
            except Exception as exc:
                _log(f"ROW_FAIL {ticker} {i} {exc}")
        cohort_rows[cohort] = {"symbols": block["symbols"], "rows": rows,
                               "bar_date": block["bar_date"], "variant": block["variant"],
                               "patterns": block.get("patterns"),
                               "total_symbols": block.get("total_symbols", block["symbols"]),
                               "data_issues": block.get("data_issues") or {},
                               "diagnostics": _cohort_diagnostics(cframes, context, gap,
                                                                 block["bar_date"])}
    earnings, earnings_diag = _earnings_block(
        [t for t in frames if t in signal_days], signal_days)
    for row in (r for block in cohort_rows.values() for r in block.get("rows", [])):
        feature = earnings.get((row["ticker"], row["signal_date"])) or {}
        row.update({k: (None if isinstance(v, float) and not np.isfinite(v) else v)
                    for k, v in feature.items()})
        block = cohorts[row["cohort"]]
        row["stages"] = _stage_decisions(row, config["stage_order"], config["stage_labels"],
                                         block.get("stage_params") or {})
        row["name"] = names.get(row["ticker"])
    output = {"generated_at_kst": str(pd.Timestamp.now(tz="Asia/Seoul")),
              "status": "RESEARCH_ONLY_NOT_LIVE_APPROVED",
              "basis": {"source_summary": str(summary_path),
                        "source_report_created_utc": (bd.load_summary(summary_path) or {}).get("source", {}).get("report_created_utc"),
                        "universe": {"source": universe_source,
                                     "symbols": {name: len(block["instruments"])
                                                 for name, block in cohorts.items()}},
                        "price_source": "FinanceDataReader → NAVER via providers.get_historical_prices",
                        "entry_patterns": {"scope": LIVE_PATTERN_SCOPE,
                                           "patterns": list(LIVE_PATTERNS),
                                           "labels": {name: PATTERN_LABELS.get(name, name)
                                                      for name in LIVE_PATTERNS}},
                        "flow_source": "NAVER mobile stock trend API via providers.get_historical_investor_flows",
                        "disclosure_window_start": DISCLOSURE_START,
                        "sample_start": config["sample_start"],
                        "recent_bars": recent_bars,
                        "earnings": earnings_diag},
              "market_series": {k: {"status": v.get("status"), "last_date": v.get("last_date"),
                                    "source": v.get("source")} for k, v in macro_diag.items()},
              "price_sources": sources, "price_errors": price_errors,
              "expected_closed_sessions": expected_dates,
              "stale_market_index":stale_index,"price_retry_recovered":retry_recovered,
              "disclosure": {k: v for k, v in disclosure_diag.items() if k != "errors"},
              "flow": {**{k: v for k, v in flow_diag.items() if k != "errors"},
                       "error_n": len(flow_diag["errors"]),
                       "errors": flow_diag["errors"][:5]},
              "cohorts": {}, "notes": []}
    for cohort, block in cohort_rows.items():
        if "rows" not in block:
            output["cohorts"][cohort] = block
            continue
        rows = block["rows"]
        label = cohorts[cohort].get("selected_label")
        bar_date = block.get("bar_date")
        today = [row for row in rows if row["signal_date"] == bar_date]
        # 종가 교차검증 2% 초과 불일치 오늘 신호는 today_signals에서 유보한다.
        _gate_today_quotes(today, sources, MARKET)
        counts = {name: 0 for name in config["stage_order"]}
        for row in rows:
            for name, decision in row["stages"].items():
                if decision["accepted"]:
                    counts[name] = counts.get(name, 0) + 1
        s_plus_rows = [row for row in today if (row.get("elite") or {}).get("s_plus") is True
                       and not row.get("quote_blocked")]
        output["cohorts"][cohort] = {
            "symbols": block["symbols"], "signal_bar_date": bar_date,
            "selected_label": label, "legacy_variant": block.get("variant"),
            "pattern_scope": LIVE_PATTERN_SCOPE,
            "patterns": block.get("patterns") or list(LIVE_PATTERNS),
            "raw_signal_n": len(today),
            "quote_blocked_n": sum(1 for row in today if row.get("quote_blocked")),
            "counts_by_stage": counts,
            # 표의 🟢 매수 후보 = B+D+E 통과 + S+ 4조건 통과(같은 신호일).
            "s_plus_n": len(s_plus_rows),
            "s_plus_bde_n": sum(1 for row in s_plus_rows
                                if ((row.get("stages") or {}).get("B+D+E") or {}).get("accepted") is True),
            "today_signals": sorted(today, key=lambda r: (r["ticker"], r["strategy"])),
            "recent_signals": sorted(rows, key=lambda r: (r["signal_date"], r["ticker"],
                                                          r["strategy"]),
                                     reverse=True)[:20],
            "diagnostics": block.get("diagnostics"),
        }
    # 🔎 수급 결측 투명 표기(관측 로그 전용): 신호일 기관 수급이 결측이라 직전 확정치(D-1)를
    # 함께 남긴 행만 모은다. 🟢 매수 판정은 현행대로 결측=미달을 유지하며 이 값으로 올리지 않는다.
    fallback_rows = []
    for cohort, block in cohort_rows.items():
        for row in block.get("rows") or []:
            elite = row.get("elite") or {}
            if isinstance(elite, dict) and elite.get("inst_buy_d1_fallback") is not None:
                fallback_rows.append({"cohort": cohort, "ticker": row.get("ticker"),
                                      "name": row.get("name"), "signal_date": row.get("signal_date"),
                                      "inst_buy": elite.get("inst_buy"),
                                      "inst_buy_d1_fallback": elite.get("inst_buy_d1_fallback"),
                                      "inst_buy_d1_fallback_date": elite.get("inst_buy_d1_fallback_date"),
                                      "reason": elite.get("inst_buy_d1_fallback_reason")})
    output["supply_fallback_log"] = {"reason": s_plus_pattern.D1_FALLBACK_REASON,
                                     "n": len(fallback_rows), "rows": fallback_rows}
    bar_dates = [b.get("signal_bar_date") for b in output["cohorts"].values() if b.get("signal_bar_date")]
    output["signal_bar_date"] = max(bar_dates) if bar_dates else None
    # 🧮 매수 0건(또는 N건) 이유 분해: 전체 스캔 대상이 어느 단계에서 걸러졌는지 숫자로 남긴다.
    output["screening_breakdown"] = _screening_breakdown(cohort_rows,
                                                          output["signal_bar_date"],
                                                          output["generated_at_kst"])
    if earnings_diag["mode"] == "abstain_no_api_key":
        output["notes"].append("OpenDART 키가 없어 E(실적) 단계는 판정 보류(ABSTAIN)입니다. "
                               "보류는 통과도 탈락도 아니며, B+D+E 판정을 확정하려면 키가 있는 환경에서 다시 실행해야 합니다.")
    for cohort, block in output["cohorts"].items():
        block["research"] = us_research_badge.cohort_status(cohort)
    if us_research:
        from universe import NASDAQ_SNAPSHOT, NASDAQ_SNAPSHOT_ASOF, NASDAQ_SNAPSHOT_SOURCE, nasdaq_top100
        _log("US RESEARCH CLASSIFY")
        if production:
            us_rows,us_source=nasdaq_top100()
            nasdaq_symbols=[t for t,_,_ in us_rows if t!="SOXL"]
            names.update({t:n for t,n,_ in us_rows})
        else:
            nasdaq_symbols=[t for t in NASDAQ_SNAPSHOT if t!="SOXL"]
            us_source=f"{NASDAQ_SNAPSHOT_ASOF} 공식 정기변경 반영 저장 목록"
        if len(nasdaq_symbols)!=100 or len(set(nasdaq_symbols))!=100:
            raise ValueError("나스닥100 100개사 검사 유니버스 확인 실패")
        index_row = us_research_badge.latest_index_row(macro)
        output["us_research"] = _us_research_block(
            nasdaq_symbols, frames, sources, price_errors,
            index_row, limit=limit, start_date=config["sample_start"],
            expected_last=expected_dates.get("NASDAQ100"))
        output["us_research"]["universe"]={"source":us_source,"fallback_asof":NASDAQ_SNAPSHOT_ASOF,
            "official_change_source":NASDAQ_SNAPSHOT_SOURCE,"tickers":nasdaq_symbols,
            "company_count":100,"share_class_policy":"Alphabet GOOGL only"}
        output["basis"]["universe"]["symbols"]["US"]=len(nasdaq_symbols)
        output["basis"]["universe"]["source"]["NASDAQ100"]=us_source
        _log("US_RESEARCH " + json.dumps(
            {k: v for k, v in output["us_research"].items() if k in ("status", "counts")},
            ensure_ascii=False))
        output["notes"].append(
            "나스닥100은 B+D+E 대신 연구 기준(" + us_research_badge.STAGE + ", 기대 승률 55% 안팎)으로 판정했습니다. "
            "TIGER 커버드콜 2종과 SOXL은 표본 부족(기준 없음)입니다.")
    output["notes"].append("이 화면은 오늘 종가의 원신호에 감사 게이트를 그대로 적용한 결과이며, "
                           "게이트 기준·기간 상수는 감사와 동일합니다. 감사 표본(63종목)과 달리 "
                           "검사 대상만 앱 본화면과 같은 코스피 100·코스닥 100으로 넓혔습니다.")
    output["notes"].append(
        "원신호는 단일 전략이 아니라 5패턴 합산(고점 돌파형·눌림목 반등형·MACD 재상승형·"
        "눌림목 균형형·MACD 균형형) 중 하나라도 통과한 종목이며, 같은 종목·같은 날에 "
        "여러 패턴이 겹치면 한 줄로 합쳐 패턴 이름만 모두 적었습니다. B+D+E·S+ 4조건 "
        "판정 기준은 패턴과 무관하게 종목·신호일 단위로 동일합니다.")
    if disclosure_diag["requested"]:
        output["notes"].append(
            f"공시·실적은 검사 200종목 중 원신호(진입 패턴)가 나온 {disclosure_diag['requested']}종목만 "
            "조회했습니다. 신호가 없는 종목은 게이트 입력이 필요하지 않아 조회하지 않았습니다.")
    if flow_diag["requested"] and flow_diag["available"] < flow_diag["requested"]:
        output["notes"].append(
            f"외국인·기관 수급을 {flow_diag['available']}/{flow_diag['requested']}종목만 불러왔습니다. "
            "못 불러온 종목은 수급 피처를 결측으로 두었고(0으로 채우지 않음) 다른 피처는 그대로입니다.")
    output["notes"].append("연구용입니다. 실전 매수 승인이 아니며 주문 기능은 없습니다.")
    # 📒 실전 신호 자동 기록부: 오늘 새 🟢 매수·🟡 관심 신호를 중복 없이 누적하고
    # 기존 신호의 5·10거래일 결과를 갱신한다. 기록부 실패가 라이브 후보 저장을 막지 않게 격리한다.
    ledger_target = Path(ledger_path) if ledger_path is not None else default_ledger_path(out_path)
    try:
        ledger = update_live_ledger(output, frames, macro=macro, ledger_path=ledger_target)
        output["live_signal_ledger"] = {
            "path": str(ledger_target),
            "updated_at_kst": ledger.get("updated_at_kst"),
            "total_n": (ledger.get("summary") or {}).get("total_n", 0),
            "buy_n": (ledger.get("summary") or {}).get("buy_n", 0),
            "watch_n": (ledger.get("summary") or {}).get("watch_n", 0),
            "note": "누적 실전 신호 기록부(방향 적중과 실제 매수 수익률은 분리 집계)."}
        _log("LEDGER " + json.dumps(output["live_signal_ledger"], ensure_ascii=False))
    except Exception as exc:  # noqa: BLE001
        _log(f"LEDGER_FAIL {type(exc).__name__}: {exc}")
        output["live_signal_ledger"] = {"path": str(ledger_target), "error": f"{type(exc).__name__}: {exc}"}
        output["notes"].append("실전 신호 기록부 갱신에 실패했습니다(후보 판정에는 영향 없음). 다음 갱신에서 다시 시도합니다.")
    # Paper account state is carried forward in the same file the nightly task already publishes.
    # Do not start a paper experiment during partial research runs.
    out_path = Path(out_path)
    if limit is None:
        previous_paper = None
        try:
            if out_path.exists():
                previous_paper = json.loads(out_path.read_text(encoding="utf-8")).get("paper_portfolio")
            # Retain prices for positions whose stocks dropped out of the current universe.
            for sig in (previous_paper or {}).get("signals", {}).values():
                ticker = sig.get("ticker")
                if sig.get("status") not in ("OPEN", "PENDING", "PENDING_VERIFY") or not ticker or ticker in frames:
                    continue
                try:
                    frames[ticker], _ = get_historical_prices(ticker, MARKET.get(sig.get("cohort"), "US"), start_date=config["sample_start"], min_bars=1, expected_last=(paper_portfolio._market_dates(macro,sig.get("cohort"),scan_now) or [None])[-1])
                except Exception:
                    pass
            paper_input=output
            if production:
                try:
                    output["general_watch"],paper_input=_general_watch_and_paper(
                        output,frames,flow_frames,sources,expected_dates,
                        tickers_by_cohort,names,macro,scan_now,nasdaq_tickers=nasdaq_symbols)
                    _log("GENERAL_WATCH " + json.dumps({k:v for k,v in output["general_watch"].items() if k!="groups"},ensure_ascii=False))
                except Exception as exc:
                    output["general_watch"]={"status":"unavailable","count":None,"error":str(exc)[:160]}
                    _log("GENERAL_WATCH_FAIL " + output["general_watch"]["error"])
            output["paper_portfolio"] = paper_portfolio.update(previous_paper, paper_input, frames, macro)
        except Exception as exc:
            # Preserve state on failure, and never label failure as zero signals.
            if previous_paper is not None:
                output["paper_portfolio"] = previous_paper
            output["paper_portfolio_error"] = f"{type(exc).__name__}: {exc}"
            _log("PAPER_FAIL " + output["paper_portfolio_error"])
    # 🛡️ 나쁜 스냅샷 덮어쓰기 방지: 미국/SOXL 핵심 지표가 비었거나 직전 정상치보다
    # 명백히 퇴화했으면 덮어쓰지 않고 직전 정상 필드를 보존한다(판정 규칙 변화 없음).
    previous_snapshot = None
    try:
        if out_path.exists():
            previous_snapshot = json.loads(out_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        previous_snapshot = None
    guard_report = snapshot_guard.protect(output, previous_snapshot)
    if guard_report.get("triggered"):
        _log("SNAPSHOT_GUARD " + json.dumps(guard_report, ensure_ascii=False))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(strict_json.dumps(output), encoding="utf-8")
    _log("WROTE " + str(out_path) + " " + json.dumps(
        {"bar": output["signal_bar_date"],
         "counts": {c: b.get("counts_by_stage") for c, b in output["cohorts"].items()},
         "raw": {c: b.get("raw_signal_n") for c, b in output["cohorts"].items()},
         "breakdown": {k: v for k, v in (output.get("screening_breakdown") or {}).items()
                       if k in BREAKDOWN_SUM_KEYS}}, ensure_ascii=False))
    return output


def status(path=OUT_PATH):
    if not Path(path).exists():
        print("NO_LIVE_FILE " + str(path))
        return 1
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    print(json.dumps({"generated_at_kst": data.get("generated_at_kst"),
                      "signal_bar_date": data.get("signal_bar_date"),
                      "counts": {c: b.get("counts_by_stage") for c, b in (data.get("cohorts") or {}).items()},
                      "raw_signal_n": {c: b.get("raw_signal_n") for c, b in (data.get("cohorts") or {}).items()},
                      "breakdown": {k: v for k, v in (data.get("screening_breakdown") or {}).items()
                                    if k in BREAKDOWN_SUM_KEYS},
                      "ledger": data.get("live_signal_ledger"),
                      "research": {c: (b.get("research") or {}).get("status")
                                   for c, b in (data.get("cohorts") or {}).items()},
                      "us_research": {k: v for k, v in (data.get("us_research") or {}).items()
                                       if k in ("status", "counts", "index_ticker", "stage")},
                      "notes": data.get("notes")}, ensure_ascii=False, indent=1))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="오늘 종가 B+D+E 후보 판정")
    parser.add_argument("--limit", type=int, default=None, help="이번 실행에서 가져올 종목 수 상한")
    parser.add_argument("--recent-bars", type=int, default=RECENT_BARS)
    parser.add_argument("--summary", default=str(SUMMARY_PATH))
    parser.add_argument("--out", default=str(OUT_PATH))
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--us-research", action="store_true",
                        help="나스닥100 연구 기준(🟢 매수(연구)) 오늘 판정도 함께 계산")
    args = parser.parse_args(argv)
    if args.status:
        return status(args.out)
    run(limit=args.limit, summary_path=args.summary, out_path=args.out,
        recent_bars=args.recent_bars, us_research=args.us_research)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
