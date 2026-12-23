"""종목별 분석 표의 🟢 매수를 정예(B+D+E + S+) 통과 종목에만 남기는 화면 계층.

왜 필요한가
- 표의 원신호(engine)는 1차 예선(점수·수급·손익비)만 통과해도 '매수 검토'가 된다.
  상단 `🧭 B+D+E 실전 필터`가 보여 주는 정예(과거 매수 승률 74%대)와 뜻이 달라,
  표의 🟢 매수를 74% 신호로 오해하게 만들었다(2026-12-03 사용자 지적).
- 1차 수정에서 🟢 매수를 B+D+E(과거 승률 51.6%)까지만 걸렀는데, 정예 패턴의 핵심인
  S+ 4조건(60일 고점 -3% 이내 · 거래량 20일평균 2.0배 · 기관 5일 순매수>0 · RSI 50~68)이
  빠져 있었다. 사용자 선택(2026-12-03)으로 S+까지 요구하도록 더 조였다.
- 정예 판정은 상단 패널과 같은 파일(`data/live-candidates-latest.json`)에서만 읽는다.
  게이트를 여기서 다시 계산하지 않는 이유: 표와 상단이 서로 다른 말을 하면 안 되기 때문.
  S+ 지표는 `live_screen.py`가 감사와 같은 정의(`s_plus_pattern.py`)로 계산해 파일에 남긴다.

표시 규칙
- 원신호(1차 예선)는 2026-12-05부터 단일 전략이 아니라 **5패턴 합산**(고점 돌파형·눌림목
  반등형·MACD 재상승형·눌림목 균형형·MACD 균형형) 중 하나를 통과한 종목이다. 이 파일은
  그 판정을 다시 계산하지 않고 `data/live-candidates-latest.json`의 결과만 읽는다.
- 🟢 매수 = 5패턴 합산 원신호 + B+D+E 통과 + S+ 4조건 통과(같은 기준일).
- 🟡 관심 = 1차 예선만 통과했거나, B+D+E는 통과했는데 S+가 미달·결측이거나,
  정예 판정 대상이 아니거나, 정예 자료가 없음.
  (관심·관망·매도는 올리지 않는다. 이 계층은 '내리기'만 한다.)
- 원신호는 `매매 판단 상세` 열과 CSV에 그대로 남고, 판정 사유는 `B+D+E+S+ 판정` 열에 적는다.

안전 기본값
- 정예 자료가 없거나(파일 없음) 기준일이 오래됐으면(3일 초과) 🟢 매수를 잠근다.
- 생성 코드가 S+ 지표를 남기지 않은 파일(옛 형식)이면 S+ 결측으로 보고 🟢 매수를 주지 않는다.
- RISK_OFF 등으로 정예 후보가 0건이면 통과 집합이 비어 어떤 종목에도 🟢 매수가 뜨지 않는다.
"""
from __future__ import annotations

import pandas as pd

import signal_badge
import quote_gate
import s_plus_pattern
import us_research_badge

ELITE_STAGE = "B+D+E"
JUDGE_COLUMN = "B+D+E+S+ 판정"
PASSED = "통과"
NOT_PASSED = "미통과"
NOT_EVALUATED = "평가 대상 아님"
STALE_AFTER_DAYS = 3

# 화면 시장 코드 → 정예 판정 코호트(B+D+E 감사 코호트와 같은 이름).
# 미국 종목은 DART 공시·OpenDART 실적 게이트를 적용할 수 없어 판정 대상에 넣지 않는다.
MARKET_COHORTS = {"KR": ("KOSPI", "TIGER_ETF"), "KQ": ("KOSDAQ",), "US": ()}
MARKET_LABELS = {"KR": "코스피", "KQ": "코스닥", "US": "나스닥"}

MARKET_NOTES = {
    "US": ("코스피·코스닥의 🟢 매수 기준(B+D+E+S+, ELITE-S+UPC)은 한국 공시(D·E)와 외국인·기관 수급(S+)을 "
           "필요로 해 미국 종목에는 적용되지 않습니다. 나스닥 표는 대신 나스닥100 전용 연구 기준을 쓰고 "
           "통과 종목에만 🟢 매수(연구)를 붙입니다(기대 승률 55% 안팎, 코스피·코스닥 70%대 매수 기준과 다른 기준)."),
    "KR": ("🟢 매수 판정은 라이브 검사 대상 코스피 100종목의 오늘 종가 신호에서 계산합니다. "
           "원신호는 5패턴 합산(고점 돌파·눌림목 반등·MACD 재상승 + 눌림목/MACD 균형형) 중 하나를 통과한 "
           "종목이고, 오늘 신호가 없거나 B+D+E·S+ 4조건을 못 넘으면 🟢 매수로 올리지 않습니다. "
           "과거 성적의 감사 표본은 코스피 30종목입니다."),
    "KQ": ("🟢 매수 판정은 라이브 검사 대상 코스닥 100종목의 오늘 종가 신호에서 계산합니다. "
           "원신호는 5패턴 합산(고점 돌파·눌림목 반등·MACD 재상승 + 눌림목/MACD 균형형) 중 하나를 통과한 "
           "종목이고, 오늘 신호가 없거나 B+D+E·S+ 4조건을 못 넘으면 🟢 매수로 올리지 않습니다. "
           "과거 성적의 감사 표본은 코스닥 30종목입니다."),
}

# 상단 🧭 패널이 보여 주는 정예 등급. 표의 🟢 매수는 이 등급의 감사 코호트에서
# 오늘 B+D+E + S+ 판정까지 통과한 종목이다(등급 자체는 연구용 과거 성적).
ELITE_GRADE = "ELITE-S+UPC"
ELITE_GRADE_LABEL = "매수 기준 등급 ELITE-S+UPC"

# 표의 🟢 매수에 더하는 S+ 정예 패턴 4조건. 정의는 `s_plus_pattern.py`(=감사
# `elite_filter_audit.elite_flags`의 elite_plus) 한 곳에서만 가져온다.
S_PLUS_RULE_TEXT = s_plus_pattern.RULE_TEXT
S_PLUS_GRADE = "ELITE+"          # 감사에서 B(시장국면) + S+ 4조건을 낸 등급
S_PLUS_GRADE_LABEL = "S+ 4조건(감사 ELITE+, 5패턴 합산 기준) 과거(개발구간)"
S_PLUS_SCOPE_NAMES = {"single_variant": "단일전략", "pooled_family": "5패턴 합산"}
# 라이브 원신호가 2026-12-05부터 5패턴 합산으로 바뀌었으므로, 과거 성적도 같은
# pooled_family를 먼저 쓴다(없으면 단일전략으로 대체).
S_PLUS_SCOPE_ORDER = ("pooled_family", "single_variant")
S_PLUS_MISSING_TEXT = "S+ 판정 자료 없음(옛 라이브 파일)"

# bde_dashboard의 사유 코드 → 화면 문장. 순환 참조를 피하려고 값만 복사해 둔다.
REASON_TEXT = {
    "MARKET_REGIME_RISK_OFF": "시장 위험국면(RISK_OFF) — 신규 진입 차단",
    "PERIODIC_REPORT_TOO_RECENT": "정기보고서 제출 후 대기 거래일 미달",
    "BAD_TITLE_WITHIN_60_DAYS": "60거래일 내 악성 공시",
    "MISSING_DISCLOSURE_FEATURES": "공시 데이터 없음",
    "MISSING_TREND_FEATURES": "추세 지표 누락",
    "MARKET_MA200_GAP_BELOW_FLOOR": "시장 200일선 갭 하한 미달",
    "STOCK_TREND_200_NOT_POSITIVE": "종목 200일선 추세 음수",
    "RELATIVE_STRENGTH_60D_NOT_POSITIVE": "60일 상대강도 음수",
    "VOLATILITY_ABOVE_CAP": "변동성 상한 초과",
    "EARNINGS_THRESHOLD_NOT_MET": "실적 기준 미달",
    "OVERLAP_WITH_AN_EARLIER_ACCEPTED_TRADE": "앞선 채택 거래와 보유기간 중복",
    "STAGE_NOT_EVALUATED": "단계 미평가",
    # live_screen이 종가 교차검증 2% 초과 불일치로 today_signals를 유보한 경우.
    "QUOTE_MISMATCH_GT_2PCT": "종가 교차검증 2% 초과 불일치 — 매수 보류",
}

NO_SIGNAL_TEXT = "오늘 매수 신호 없음"
OUTSIDE_TEXT = "오늘 매수 판정 기록 없음"
NO_DATA_TEXT = "매수 판정 자료 없음"


def _text(value):
    """NaN/None/숫자를 안전한 문자열로."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def code_of(value):
    """종목 코드를 맞춰 본다. 국내 코드는 6자리 문자열로 채운다(5930 → 005930)."""
    text = _text(value)
    if text.endswith(".0"):
        text = text[:-2]
    if text.isdigit() and len(text) < 6:
        return text.zfill(6)
    return text


def _today(now=None):
    if now is None:
        return pd.Timestamp.now(tz="Asia/Seoul").date()
    stamp = pd.Timestamp(now)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("Asia/Seoul")
    return stamp.date()


def _age_days(bar_date, now=None):
    if not bar_date:
        return None
    try:
        bar = pd.Timestamp(bar_date).date()
    except (TypeError, ValueError):
        return None
    return (_today(now) - bar).days


def _grade_stats(summary):
    """감사 요약(`data/bde-latest.json`)의 정예 등급 성적을 코호트별로 뽑는다.

    값이 없으면 그 코호트는 빼고, 추정해서 채우지 않는다.
    """
    cohorts = ((summary or {}).get("elite") or {}).get("cohorts") or {}
    stats = {}
    for cohort, block in cohorts.items():
        scopes = (block or {}).get("scopes") or {}
        stages = ((scopes.get("pooled_family") or {}).get("stages") or {})
        entry = stages.get(ELITE_GRADE) or {}
        dev = entry.get("development") or {}
        val = entry.get("validation") or {}
        if not dev.get("trades"):
            continue
        stats[cohort] = {"trades": int(dev.get("trades")),
                         "win_rate_pct": dev.get("win_rate_pct"),
                         "profit_factor": dev.get("profit_factor"),
                         "validation_trades": val.get("trades") or 0,
                         "validation_win_rate_pct": val.get("win_rate_pct")}
    return stats


def grade_line(stats):
    """정예 등급의 코호트별·합산 과거 성적 한 줄. 숫자는 감사가 낸 값을 반올림만 한다."""
    if not stats:
        return ""
    names = {"KOSPI": "코스피", "KOSDAQ": "코스닥"}

    def pct(value):
        return "—" if value is None else f"{float(value):.1f}%"

    parts, validation = [], []
    for cohort in ("KOSPI", "KOSDAQ"):
        entry = stats.get(cohort)
        if not entry:
            continue
        parts.append(f"{names[cohort]} {entry['trades']}건 {pct(entry.get('win_rate_pct'))}")
        val_trades = entry.get("validation_trades") or 0
        validation.append(f"{names[cohort]} "
                          + (f"{val_trades}건 {pct(entry.get('validation_win_rate_pct'))}"
                             if val_trades else "0건"))
    if len(parts) > 1:
        trades = sum(stats[name]["trades"] for name in ("KOSPI", "KOSDAQ") if stats.get(name))
        wins = sum(round(stats[name]["trades"] * float(stats[name]["win_rate_pct"]) / 100.0)
                   for name in ("KOSPI", "KOSDAQ")
                   if stats.get(name) and stats[name].get("win_rate_pct") is not None)
        if trades:
            parts.append(f"합산 {trades}건 {100.0 * wins / trades:.1f}%")
    return (ELITE_GRADE_LABEL + " 과거(개발구간): " + " · ".join(parts)
            + " (검증: " + " · ".join(validation) + ")")


def _s_plus_stats(summary):
    """S+ 4조건(감사 ELITE+)의 코호트별 과거 성적을 뽑는다.

    라이브 원신호가 5패턴 합산이므로 감사의 pooled_family(5패턴 합산)를 먼저 쓴다.
    그 값이 없으면 단일전략으로 대체하고, 어느 쪽도 없으면 그 코호트는 비운다.
    값이 없으면 추정해서 채우지 않는다.
    """
    cohorts = ((summary or {}).get("elite") or {}).get("cohorts") or {}
    stats = {}
    for cohort, block in cohorts.items():
        scopes = (block or {}).get("scopes") or {}
        for scope in S_PLUS_SCOPE_ORDER:
            entry = ((scopes.get(scope) or {}).get("stages") or {}).get(S_PLUS_GRADE) or {}
            dev = entry.get("development") or {}
            if not dev.get("trades"):
                continue
            val = entry.get("validation") or {}
            stats[cohort] = {"scope": scope, "scope_label": S_PLUS_SCOPE_NAMES[scope],
                             "trades": int(dev["trades"]),
                             "win_rate_pct": dev.get("win_rate_pct"),
                             "validation_trades": val.get("trades") or 0,
                             "validation_win_rate_pct": val.get("win_rate_pct")}
            break
    return stats


def s_plus_grade_line(stats):
    """S+ 4조건의 코호트별·과거 성적 한 줄. 숫자는 감사 값을 반올림만 한다."""
    if not stats:
        return ""
    names = {"KOSPI": "코스피", "KOSDAQ": "코스닥"}

    def pct(value):
        return "—" if value is None else f"{float(value):.1f}%"

    parts, validation = [], []
    for cohort in ("KOSPI", "KOSDAQ"):
        entry = stats.get(cohort)
        if not entry:
            continue
        parts.append(f"{names[cohort]} {entry['trades']}건 {pct(entry.get('win_rate_pct'))}"
                     f"({entry.get('scope_label')})")
        trades = entry.get("validation_trades") or 0
        validation.append(f"{names[cohort]} "
                          + (f"{trades}건 {pct(entry.get('validation_win_rate_pct'))}" if trades else "0건"))
    return (S_PLUS_GRADE_LABEL + ": " + " · ".join(parts)
            + " (검증: " + " · ".join(validation) + ")")


def snapshot(live, summary=None, now=None):
    """상단 B+D+E 패널과 같은 파일에서 정예 통과 종목을 뽑는다.

    `live`는 `data/live-candidates-latest.json`을 읽은 dict, `summary`는
    `data/bde-latest.json`(감사 코호트 종목 확인용, 없어도 된다).
    없는 값은 추정하지 않고 비워 둔다.
    """
    snap = {"status": "missing", "bar_date": _text((live or {}).get("signal_bar_date")),
            "age_days": None, "fresh": False, "cohorts": {}, "grades": _grade_stats(summary),
            "s_plus": _s_plus_stats(summary)}
    if not isinstance(live, dict) or not live.get("cohorts"):
        return snap
    age = _age_days(snap["bar_date"], now)
    snap["age_days"] = age
    snap["fresh"] = age is not None and 0 <= age <= STALE_AFTER_DAYS
    snap["status"] = "ok"
    summary_cohorts = (summary or {}).get("cohorts") or {}
    for cohort, block in (live.get("cohorts") or {}).items():
        block = block or {}
        instruments = set()
        for item in ((summary_cohorts.get(cohort) or {}).get("instruments") or []):
            code = code_of(item.get("ticker") if isinstance(item, dict) else item)
            if code:
                instruments.add(code)
        passed, reasons = {}, {}
        for row in block.get("today_signals") or []:
            code = code_of((row or {}).get("ticker"))
            if not code or code in passed:
                continue
            # 종가 교차검증 2% 초과 불일치 행은 단계 통과 여부와 무관하게 유보한다.
            if quote_gate.blocked((row or {}).get("quote_check")) or (row or {}).get("quote_blocked") is True:
                reasons[code] = "QUOTE_MISMATCH_GT_2PCT"
                continue
            decision = ((row or {}).get("stages") or {}).get(ELITE_STAGE) or {}
            if decision.get("accepted") is not True:
                reasons[code] = decision.get("reason") or NO_SIGNAL_TEXT
                continue
            # B+D+E를 통과해도 S+ 4조건이 모두 참일 때만 통과. 결측(None)은 미달로 본다.
            s_plus = (row or {}).get("elite")
            if isinstance(s_plus, dict) and s_plus.get("s_plus") is True:
                passed[code] = (row or {}).get("name")
                reasons.pop(code, None)
            elif isinstance(s_plus, dict):
                reasons[code] = s_plus_pattern.failed_text(s_plus) or "S+ 조건 미달"
            else:
                reasons[code] = S_PLUS_MISSING_TEXT
        # A published production snapshot can be dated only yesterday yet still be stale.
        # Never promote such a cohort to a new buy after the next market close.
        if live.get("_refresh_source"):
            try:
                from market_sessions import latest_closed_session
                expected=latest_closed_session(cohort,now)
                if _text(block.get("signal_bar_date")) != expected:
                    for code in list(passed):
                        reasons[code]="최신 종가 미확인"
                    passed={}
            except Exception:
                passed={}
        snap["cohorts"][cohort] = {
            "passed": passed, "reasons": reasons, "instruments": instruments,
            "bar_date": _text(block.get("signal_bar_date")),
            "regime": (block.get("diagnostics") or {}).get("market_regime"),
            "selected": block.get("selected_label")}
    return snap


def _cohorts_for(snap, market):
    return [snap["cohorts"][name] for name in MARKET_COHORTS.get(market, ())
            if name in (snap.get("cohorts") or {})]


def verdict(snap, market, code):
    """한 종목의 정예 판정 → (상태, 사유 문장)."""
    code = code_of(code)
    if (snap or {}).get("status") != "ok":
        return NOT_EVALUATED, NO_DATA_TEXT
    if not snap.get("fresh"):
        age = snap.get("age_days")
        return NOT_EVALUATED, ("매수 판정 기준일이 " + (f"{age}일 전" if age is not None else "없음")
                               + "이라 잠금")
    cohorts = _cohorts_for(snap, market)
    if not cohorts:
        return NOT_EVALUATED, "매수 판정 대상이 아닌 시장"
    for block in cohorts:
        if code and code in block["passed"]:
            return PASSED, ""
    note = us_research_badge.no_baseline_note_for(code)
    for block in cohorts:
        reason = block["reasons"].get(code)
        if reason:
            text = REASON_TEXT.get(reason, reason)
            return NOT_PASSED, (text + note) if note else text
        if code and code in block["instruments"]:
            return NOT_PASSED, (NO_SIGNAL_TEXT + note) if note else NO_SIGNAL_TEXT
    return NOT_EVALUATED, OUTSIDE_TEXT


def _label(snap, market, code):
    """한 종목의 판정 열 문장(상태 + 사우)."""
    state, reason = verdict(snap, market, code)
    if state == PASSED:
        return PASSED
    if state == NOT_PASSED:
        return f"{NOT_PASSED} · {reason}" if reason else NOT_PASSED
    return f"{NOT_EVALUATED} · {reason}" if reason else NOT_EVALUATED


def judge(frame, snap, market, ticker_column="코드", badge_column=None, detail_column=None):
    """배지 표 사본에서 정예를 통과하지 못한 🟢 매수를 🟡 관심으로 내린다.

    이미 원신호가 배지로 바뀐 표(`signal_badge.badge_frame`)를 받는다. 원본 frame은 건드리지 않는다.
    미국(US)은 B+D+E·S+ 정예 대신 나스닥100 연구 기준을 쓰므로 `us_research_badge`가 판정한다.
    """
    if market == "US":
        return us_research_badge.judge(frame, badge_column=badge_column,
                                       detail_column=detail_column)
    badge_column = badge_column or signal_badge.BADGE_COLUMN
    detail_column = detail_column or signal_badge.DETAIL_COLUMN
    view = frame.copy()
    if badge_column not in view.columns:
        return view
    if ticker_column in view.columns:
        codes = view[ticker_column].map(code_of)
    else:
        codes = pd.Series([""] * len(view), index=view.index)
    results = [verdict(snap, market, code) for code in codes]
    states = [state for state, _ in results]
    labels = [_label(snap, market, code) for code in codes]
    # 표 행 자체에 종가 교차검증 2% 초과 불일치가 적혀 있으면 정예 통과와 무관하게
    # 🟢 매수를 주지 않는다(오래된 세션·다른 경로의 행까지 같은 규칙으로 막는다).
    quote_blocked = _quote_blocked_rows(view)
    for i, blocked in enumerate(quote_blocked):
        if blocked:
            states[i] = NOT_PASSED
            labels[i] = f"{NOT_PASSED} · {quote_gate.HOLD_LABEL}"
    anchor = detail_column if detail_column in view.columns else badge_column
    position = list(view.columns).index(anchor) + 1
    if JUDGE_COLUMN in view.columns:
        view[JUDGE_COLUMN] = labels
    else:
        view.insert(position, JUDGE_COLUMN, labels)
    blocked = (view[badge_column] == signal_badge.BUY) & (pd.Series(states, index=view.index) != PASSED)
    if blocked.any():
        view.loc[blocked, badge_column] = signal_badge.WATCH
    return view


def _quote_blocked_rows(view):
    """표 행의 교차검증 열이 2% 초과 불일치를 가리키는지(열이 없으면 전부 False)."""
    if "종가 교차검증" in view.columns:
        return [bool(str(v).strip() == quote_gate.HOLD_LABEL) for v in view["종가 교차검증"]]
    if "종가 차이 %" in view.columns:
        diffs = pd.to_numeric(view["종가 차이 %"], errors="coerce")
        return [bool(pd.notna(v) and float(v) > quote_gate.HOLD_DIFF_PCT) for v in diffs]
    return [False] * len(view)


def annotate(frame, snap, market, ticker_column="코드"):
    """원본 행(원신호 그대로)에 판정 열만 붙인 사본. CSV처럼 원문을 보존하는 자리에 쓴다.

    미국(US)은 정예 대신 나스닥100 연구 판정 열을 이미 행에 갖고 있으므로(앱이 표를
    만들 때 계산) 정예 열을 덧붙이지 않는다. CSV에서 두 기준이 섞이지 않게 한다.
    """
    view = frame.copy()
    if market == "US" or ticker_column not in view.columns:
        return view
    view[JUDGE_COLUMN] = [_label(snap, market, code) for code in view[ticker_column].map(code_of)]
    return view


def passed_count(snap, market, codes):
    """코드 목록 중 정예를 통과한 종목 수."""
    return sum(1 for code in codes if verdict(snap, market, code)[0] == PASSED)


def rule_text(snap, market):
    """표 위에 붙일 한 줄 규칙 설명. 왜 매수가 안 뜨는지도 여기서 말한다."""
    if market == "US":
        return us_research_badge.rule_text()
    if (snap or {}).get("status") != "ok":
        return ("🟢 매수는 1차 예선(5패턴 합산) + B+D+E + S+ 4조건을 모두 통과한 종목에만 표시합니다. "
                "지금은 매수 판정 자료가 없어 🟢 매수를 잠갔습니다(안전 기본값).")
    if not snap.get("fresh"):
        age = snap.get("age_days")
        return ("🟢 매수는 1차 예선(5패턴 합산) + B+D+E + S+ 4조건을 모두 통과한 종목에만 표시합니다. "
                "매수 판정 기준일("
                + _text(snap.get("bar_date")) + ", " + (f"{age}일 전" if age is not None else "경과 확인 불가")
                + ")이 오래되어 🟢 매수를 잠갔습니다. 상단 🧭 패널에서 기준일을 확인하세요.")
    base = (f"🟢 매수 = 1차 예선(5패턴 합산 중 하나) + B+D+E + S+ 4조건({S_PLUS_RULE_TEXT})을 "
            f"모두 통과한 종목입니다. 1차 예선은 고점 돌파·눌림목 반등·MACD 재상승·눌림목 균형·"
            f"MACD 균형 5가지 진입 패턴 중 하나라도 통과하면 됩니다. "
            f"판정 기준일 {_text(snap.get('bar_date'))}(상단 🧭 B+D+E 필터와 같은 파일). ")
    base += MARKET_NOTES.get(market, "")
    splus = s_plus_grade_line(snap.get("s_plus") or {})
    if splus:
        base += (" " + splus + ". 이 성적은 감사에서 B(시장국면) 위에 S+만 얹은 등급의 값이라, "
                 "공시(D)·실적(E)까지 더한 표의 🟢 매수 조건은 이보다 더 좁습니다."
                 "(그 조합은 감사에 별도 행이 없어 성적을 따로 주장하지 않습니다.)")
    grade = grade_line(snap.get("grades") or {})
    if grade:
        base += " " + grade + ". 과거 성적은 미래 수익을 보장하지 않습니다."
    return base


def regressed_count(original, judged, badge_column=None):
    """원신호 표와 판정 후 표를 비교해 🟢 매수에서 🟡 관심으로 내린 행 수."""
    badge_column = badge_column or signal_badge.BADGE_COLUMN
    if badge_column not in original.columns or badge_column not in judged.columns:
        return 0
    before = int((original[badge_column] == signal_badge.BUY).sum())
    after = int((judged[badge_column] == signal_badge.BUY).sum())
    return max(0, before - after)
