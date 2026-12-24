"""나쁜 스냅샷이 직전 정상 미국/SOXL 필드를 덮어쓰지 않게 막는 가드.

2026-12-24 05:12 KST 갱신이 정상 스냅샷(SOXL 종가 12-22·NASDAQ100 판정 98건)을
빈 스냅샷(SOXL 기준일 없음·us_research `NO_INDEX`·판정 0건)으로 덮어쓴 사고가 있었다.
이 모듈은 새로 만든 스냅샷을 직전 발행 스냅샷과 비교해 미국/SOXL 핵심 필드가
  - 비었거나 (종가·기준일·연구 상태·판정 없음),
  - 직전 정상치보다 명백히 퇴화했으면 (기준일 후퇴, 판정 수 절반 미만)
그 부분만 직전 정상 필드로 되돌리고 사유를 남긴다.

지키는 경계:
- 판정 규칙·점수·게이트·매수 신호를 하나도 바꾸지 않는다(순수 보존).
- 국내 코호트와 가상투자 계좌(`paper_portfolio`), 신호 기록부는 건드리지 않는다.
- 직전 스냅샷이 없거나 그 필드가 정상이 아니면 아무것도 하지 않는다.
"""
from __future__ import annotations

import copy
import math

GUARD_REASON = "SNAPSHOT_GUARD: 직전 정상 미국/SOXL 필드 보존"
US_SERIES_KEYS = ("SP500", "SOX", "QQQ", "VIX")
MIN_VERDICT_RETENTION = 0.5

BREAKDOWN_SUM_KEYS = ("total_symbols", "data_unavailable", "valid_symbols", "regime_risk_off",
                      "regime_blocked_raw_signal_n", "raw_signal_n", "no_signal", "watch_n",
                      "conditions_not_met", "buy_n")
BREAKDOWN_MERGED_KEYS = ("data_unavailable_reasons", "watch_breakdown", "watch_reasons_detail")


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _date(value):
    return str(value).strip() if value else ""


def soxl_state(snapshot):
    """(정상 여부, 기준일, 종가) — SOXL 코호트와 저장된 정규장 종가."""
    snapshot = snapshot or {}
    cohort = (snapshot.get("cohorts") or {}).get("SOXL") or {}
    source = (snapshot.get("price_sources") or {}).get("SOXL") or {}
    close = _number(source.get("close"))
    bar = _date(cohort.get("signal_bar_date"))
    ok = bool(bar and close is not None and close > 0)
    return ok, bar, close


def us_research_state(snapshot):
    """(정상 여부, 지수 기준일, 판정 수) — NASDAQ100 연구 블록."""
    us = (snapshot or {}).get("us_research") or {}
    if not isinstance(us, dict):
        return False, "", 0
    bar = _date((us.get("index") or {}).get("bar_date"))
    verdicts = us.get("verdicts") or []
    count = len(verdicts) if isinstance(verdicts, list) else 0
    ok = us.get("status") == "ok" and bool(bar) and count > 0
    return ok, bar, count


def _soxl_problem(new, prev):
    prev_ok, prev_bar, _ = soxl_state(prev)
    if not prev_ok:
        return None
    new_ok, new_bar, _ = soxl_state(new)
    if not new_ok:
        return f"SOXL 핵심 지표 결손(신규 기준일 {new_bar or '없음'})"
    if new_bar < prev_bar:
        return f"SOXL 기준일 후퇴({prev_bar} → {new_bar})"
    return None


def _us_problem(new, prev):
    prev_ok, prev_bar, prev_n = us_research_state(prev)
    if not prev_ok:
        return None
    new_ok, new_bar, new_n = us_research_state(new)
    if not new_ok:
        status = ((new or {}).get("us_research") or {}).get("status") or "없음"
        return f"NASDAQ100 연구 결손(신규 상태 {status}, 판정 {new_n}건)"
    if new_bar < prev_bar:
        return f"NASDAQ100 기준일 후퇴({prev_bar} → {new_bar})"
    if prev_n >= 2 and new_n < prev_n * MIN_VERDICT_RETENTION:
        return f"NASDAQ100 판정 수 급감({prev_n} → {new_n})"
    return None


def _restore_soxl_breakdown(output, previous):
    """SOXL 분해 블록도 직전 정상값으로 되돌리고 전체 합계를 다시 맞춘다."""
    previous = previous or {}
    prev_block = ((previous.get("screening_breakdown") or {}).get("by_cohort") or {}).get("SOXL")
    breakdown = output.get("screening_breakdown")
    if not isinstance(prev_block, dict) or not isinstance(breakdown, dict):
        return False
    by_cohort = breakdown.get("by_cohort")
    if not isinstance(by_cohort, dict) or "SOXL" not in by_cohort:
        return False
    by_cohort["SOXL"] = copy.deepcopy(prev_block)
    for key in BREAKDOWN_SUM_KEYS:
        breakdown[key] = sum(int((entry or {}).get(key) or 0) for entry in by_cohort.values())
    for key in BREAKDOWN_MERGED_KEYS:
        merged = {}
        for entry in by_cohort.values():
            for name, count in ((entry or {}).get(key) or {}).items():
                merged[name] = merged.get(name, 0) + int(count or 0)
        breakdown[key] = merged
    return True


def protect(output, previous):
    """`output`(새 스냅샷)을 제자리에서 보정하고 감사 보고를 돌려준다.

    직전 정상 스냅샷보다 미국/SOXL 필드가 비거나 명백히 퇴화한 경우에만 그 필드를
    직전 값으로 보존한다. 반환값은 항상 `{triggered, reason, preserved, details, ...}`.
    """
    report = {"triggered": False, "reason": GUARD_REASON, "preserved": [], "details": []}
    if not isinstance(output, dict):
        return report
    if not isinstance(previous, dict) or not previous:
        output["snapshot_guard"] = report
        return report

    details = []
    soxl_problem = _soxl_problem(output, previous)
    if soxl_problem:
        prev_cohort = copy.deepcopy((previous.get("cohorts") or {}).get("SOXL"))
        if isinstance(prev_cohort, dict):
            output.setdefault("cohorts", {})["SOXL"] = prev_cohort
            report["preserved"].append("cohorts.SOXL")
        prev_source = copy.deepcopy((previous.get("price_sources") or {}).get("SOXL"))
        if isinstance(prev_source, dict):
            output.setdefault("price_sources", {})["SOXL"] = prev_source
            report["preserved"].append("price_sources.SOXL")
        if _restore_soxl_breakdown(output, previous):
            report["preserved"].append("screening_breakdown.by_cohort.SOXL")
        details.append(soxl_problem)

    us_problem = _us_problem(output, previous)
    if us_problem:
        prev_us = copy.deepcopy(previous.get("us_research"))
        if isinstance(prev_us, dict):
            output["us_research"] = prev_us
            report["preserved"].append("us_research")
        details.append(us_problem)

    prev_series = previous.get("market_series") or {}
    new_series = output.get("market_series")
    if not isinstance(new_series, dict):
        new_series = {}
        output["market_series"] = new_series
    for key in US_SERIES_KEYS:
        prev_entry = prev_series.get(key)
        if not isinstance(prev_entry, dict):
            continue
        prev_last = _date(prev_entry.get("last_date"))
        if not prev_last:
            continue
        new_entry = new_series.get(key)
        new_last = _date(new_entry.get("last_date")) if isinstance(new_entry, dict) else ""
        if not new_last or new_last < prev_last:
            new_series[key] = copy.deepcopy(prev_entry)
            report["preserved"].append(f"market_series.{key}")
            details.append(f"{key} 기준일 결손·후퇴({prev_last} → {new_last or '없음'})")

    if report["preserved"]:
        report["triggered"] = True
        report["details"] = details
        report["previous_generated_at_kst"] = previous.get("generated_at_kst")
        output["snapshot_guard"] = report
        notes = output.setdefault("notes", [])
        notes.append("미국/SOXL 갱신이 직전 정상 스냅샷보다 비었거나 퇴화해 직전 정상값을 보존했습니다("
                     + "; ".join(details) + "). 매수 판정 규칙은 바뀌지 않았습니다.")
        # 최상위 기준일도 보존 뒤 코호트 기준일 최댓값으로 다시 맞춘다.
        dates = [_date((block or {}).get("signal_bar_date"))
                 for block in (output.get("cohorts") or {}).values() if isinstance(block, dict)]
        dates = [value for value in dates if value]
        if dates:
            output["signal_bar_date"] = max(dates)
    else:
        output["snapshot_guard"] = report
    return report
