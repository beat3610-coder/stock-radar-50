"""종가 교차검증 2% 초과 유보가 매매 판단·배지·today_signals에 일관되게 연결되는지 (네트워크 없음)."""
import pandas as pd
import pytest

import elite_badge as e
import quote_gate as qg
import signal_badge
import us_research_badge as u


def _qc(status, diff=None, reason="동일 거래일 종가 불일치 — 매매 판단 이용 금지"):
    return {"status": status, "difference_pct": diff, "reason": reason,
            "secondary_close": None}


# --------------------------------------------------------------------------- #
# quote_gate 정책: 0.5% 경고 / 2% 유보 2단계
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("status,diff,expected", [
    ("agree", 0.0, qg.PASS),
    ("agree", None, qg.PASS),
    ("mismatch", 0.51, qg.WARN),
    ("mismatch", 1.5, qg.WARN),
    ("mismatch", 2.0, qg.WARN),       # 2.0%는 '초과'가 아니므로 경고
    ("mismatch", 2.01, qg.HOLD),      # 2% 초과는 유보
    ("mismatch", 9.9, qg.HOLD),
    ("mismatch", None, qg.HOLD),      # 차이 확인 불가 → 안전하게 유보
    ("unverified", None, qg.UNVERIFIED),
    (None, None, qg.UNVERIFIED),
])
def test_classify_two_stage_policy(status, diff, expected):
    assert qg.classify(_qc(status, diff)) == expected


def test_blocked_only_for_over_two_percent_mismatch():
    assert qg.blocked(_qc("mismatch", 2.5)) is True
    assert qg.blocked(_qc("mismatch", 1.2)) is False
    assert qg.blocked(_qc("agree", 0.0)) is False
    assert qg.blocked(_qc("unverified", None)) is False


def test_labels_match_existing_table_language():
    assert qg.label(_qc("agree", 0.0)) == "보조 시세 일치(공식값 미검증)"
    assert qg.label(_qc("mismatch", 1.2)) == "종가 소폭 차이·참고"
    assert qg.label(_qc("mismatch", 2.5)) == "종가 차이 큼·매수 보류"
    assert qg.label(_qc("unverified", None)) == "교차검증 불가"


BUY_SIGNALS = list(qg.BUY_SIGNALS)


@pytest.mark.parametrize("signal", BUY_SIGNALS)
def test_over_two_percent_mismatch_holds_every_buy_signal_including_research(signal):
    result = {"signal": signal, "entry_reason": "기존 사유"}
    out = qg.apply_to_result(result, _qc("mismatch", 2.5))
    assert out["signal"] == qg.MISMATCH_HOLD_SIGNAL == "종가 차이 큼·매수 보류"
    assert "기존 사유" in out["entry_reason"]
    assert "동일 거래일 종가 불일치" in out["entry_reason"]
    # 보류 신호는 🟢 매수 배지가 아니라 ⚪ 관망으로 표시된다.
    assert signal_badge.stage_of(out["signal"]) == signal_badge.NEUTRAL


@pytest.mark.parametrize("signal", BUY_SIGNALS)
def test_small_mismatch_only_warns_and_keeps_signal(signal):
    result = {"signal": signal, "entry_reason": "기존 사유"}
    out = qg.apply_to_result(result, _qc("mismatch", 1.2))
    assert out["signal"] == signal
    assert "동일 거래일 종가 불일치" in out["entry_reason"]


@pytest.mark.parametrize("signal", BUY_SIGNALS)
def test_unverified_keeps_existing_hold_behavior(signal):
    result = {"signal": signal, "entry_reason": "기존 사유"}
    out = qg.apply_to_result(result, _qc("unverified", None, "보조 시세 조회 불가"))
    assert out["signal"] == qg.UNVERIFIED_HOLD_SIGNAL == "시세 미검증·매수 보류"
    assert signal_badge.stage_of(out["signal"]) == signal_badge.NEUTRAL


def test_agree_leaves_result_untouched():
    result = {"signal": "매수 검토", "entry_reason": "기존 사유"}
    assert qg.apply_to_result(result, _qc("agree", 0.1)) == {
        "signal": "매수 검토", "entry_reason": "기존 사유"}


@pytest.mark.parametrize("signal", ["관찰", "축소·매도 검토", "상승 신호·매수 유보", "관찰·수급 미확인"])
def test_non_buy_signals_are_never_changed_to_hold_signal(signal):
    result = {"signal": signal, "entry_reason": "기존 사유"}
    out = qg.apply_to_result(result, _qc("mismatch", 3.0))
    assert out["signal"] == signal


# --------------------------------------------------------------------------- #
# elite_badge: today_signals + 🟢 매수 배지 차단
# --------------------------------------------------------------------------- #
S_PLUS_KEYS = ("near_high", "volume_strong", "inst_buy", "rsi_band")


def _elite(s_plus=True):
    return {key: True for key in S_PLUS_KEYS} | {"s_plus": s_plus, "missing": []}


def _today_row(ticker="005930", quote_check=None, accepted=True):
    row = {"ticker": ticker, "name": "삼성전자", "strategy": "trend_breakout",
           "signal_date": "2026-12-02", "close": 1000.0, "market_regime": "RISK_ON",
           "stages": {"B": {"accepted": True, "reason": None},
                      "B+D": {"accepted": True, "reason": None},
                      "B+D+E": {"accepted": accepted, "reason": None}},
           "elite": _elite(True)}
    if quote_check is not None:
        row["quote_check"] = quote_check
    return row


def _live(rows, bar="2026-12-02"):
    return {"signal_bar_date": bar, "cohorts": {
        "KOSPI": {"signal_bar_date": bar, "selected_label": "B+D+E",
                  "today_signals": list(rows),
                  "diagnostics": {"market_regime": "RISK_ON"}},
        "KOSDAQ": {"signal_bar_date": bar, "selected_label": "D",
                   "today_signals": [], "diagnostics": {"market_regime": "RISK_ON"}}},
        "summary": {"cohorts": {"KOSPI": {"instruments": [{"ticker": "005930"}]}}}}


@pytest.mark.parametrize("diff,passed", [(2.5, False), (1.2, True), (2.0, True)])
def test_today_signal_over_two_percent_mismatch_is_not_passed(diff, passed):
    snap = e.snapshot(_live([_today_row(quote_check=_qc("mismatch", diff))]),
                      _live([])["summary"], now="2026-12-03")
    state, reason = e.verdict(snap, "KR", "005930")
    if passed:
        assert state == e.PASSED
    else:
        assert state == e.NOT_PASSED
        assert "2% 초과" in reason


def test_today_signal_without_quote_check_stays_backward_compatible():
    snap = e.snapshot(_live([_today_row()]), _live([])["summary"], now="2026-12-03")
    assert e.verdict(snap, "KR", "005930")[0] == e.PASSED


def test_elite_judge_blocks_buy_badge_when_row_marks_quote_hold():
    snap = e.snapshot(_live([_today_row()]), _live([])["summary"], now="2026-12-03")
    shown = pd.DataFrame({"코드": ["005930", "373220"], "종목": ["삼성전자", "LG엔솔"],
                          "매매 판단": ["매수 검토", "매수 검토"],
                          "종가 교차검증": ["보조 시세 일치(공식값 미검증)", "종가 차이 큼·매수 보류"]})
    judged = e.judge(signal_badge.badge_frame(shown), snap, "KR")
    by_code = dict(zip(judged["코드"], judged[signal_badge.BADGE_COLUMN]))
    assert by_code["005930"] == signal_badge.BUY
    assert by_code["373220"] != signal_badge.BUY
    hold_label = dict(zip(judged["코드"], judged[e.JUDGE_COLUMN]))["373220"]
    assert "2% 초과" in hold_label or "종가 차이 큼" in hold_label


def test_elite_judge_blocks_buy_badge_when_diff_column_over_two_percent():
    snap = e.snapshot(_live([_today_row()]), _live([])["summary"], now="2026-12-03")
    shown = pd.DataFrame({"코드": ["005930"], "종목": ["삼성전자"],
                          "매매 판단": ["매수 검토"], "종가 차이 %": [2.4]})
    judged = e.judge(signal_badge.badge_frame(shown), snap, "KR")
    assert judged[signal_badge.BADGE_COLUMN].iloc[0] != signal_badge.BUY


# --------------------------------------------------------------------------- #
# us_research_badge: 연구 매수 배지도 2% 초과 차이에서 막힌다
# --------------------------------------------------------------------------- #
def _us_state(frame, state=u.PASSED):
    view = frame.copy()
    view[u.STATE_COLUMN] = [state] * len(view)
    view[u.JUDGE_COLUMN] = ["통과 · 55% 안팎(연구)"] * len(view)
    return view


def test_us_research_badge_will_not_promote_quote_hold_row():
    shown = pd.DataFrame({"코드": ["AAPL", "MSFT"], "종목": ["애플", "마이크로소프트"],
                          "매매 판단": ["매수 검토", "매수 검토"],
                          "종가 교차검증": ["종가 차이 큼·매수 보류", "보조 시세 일치(공식값 미검증)"]})
    judged = u.judge(_us_state(signal_badge.badge_frame(shown)))
    by_code = dict(zip(judged["코드"], judged[signal_badge.BADGE_COLUMN]))
    assert by_code["AAPL"] != signal_badge.BUY_RESEARCH
    assert by_code["MSFT"] == signal_badge.BUY_RESEARCH


def test_us_research_badge_keeps_hold_when_raw_signal_already_downgraded():
    shown = pd.DataFrame({"코드": ["AAPL"], "종목": ["애플"],
                          "매매 판단": [qg.MISMATCH_HOLD_SIGNAL]})
    judged = u.judge(_us_state(signal_badge.badge_frame(shown)))
    assert judged[signal_badge.BADGE_COLUMN].iloc[0] == signal_badge.NEUTRAL
    assert "종가 차이 큼" in judged[u.JUDGE_COLUMN].iloc[0]


# --------------------------------------------------------------------------- #
# live_screen: today_signals 유보
# --------------------------------------------------------------------------- #
def _today_stub(ticker="005930"):
    return {"ticker": ticker, "cohort": "KOSPI", "signal_date": "2026-12-02", "close": 1000.0,
            "stages": {"B": {"accepted": True, "reason": None},
                       "B+D+E": {"accepted": True, "reason": None}}}


def _run_gate(quote):
    import live_screen as ls
    row = _today_stub()
    ls._gate_today_quotes([row], {"005930": {"source": "FinanceDataReader NAVER:005930"}},
                          ls.MARKET, verifier=lambda *a, **k: quote)
    return row


def test_live_screen_quote_gate_blocks_over_two_percent_mismatch():
    row = _run_gate(_qc("mismatch", 2.5))
    assert row["quote_blocked"] is True
    assert all(d["accepted"] is False for d in row["stages"].values())
    assert all(d["reason"] == "QUOTE_MISMATCH_GT_2PCT" for d in row["stages"].values())
    assert row["quote_check"]["difference_pct"] == 2.5


@pytest.mark.parametrize("quote", [_qc("mismatch", 1.2), _qc("agree", 0.0), _qc("unverified", None)])
def test_live_screen_quote_gate_keeps_signal_below_two_percent_or_unverified(quote):
    row = _run_gate(quote)
    assert row["quote_blocked"] is False
    assert all(d["accepted"] is True for d in row["stages"].values())
    assert row["quote_check"]["status"] == quote["status"]


def test_live_screen_quote_gate_treats_verification_error_as_unverified_not_blocked():
    import live_screen as ls
    row = _today_stub()

    def boom(*args, **kwargs):
        raise RuntimeError("yfinance down")

    ls._gate_today_quotes([row], {}, ls.MARKET, verifier=boom)
    assert row["quote_check"]["status"] == "unverified"
    assert row["quote_blocked"] is False
    assert all(d["accepted"] is True for d in row["stages"].values())
