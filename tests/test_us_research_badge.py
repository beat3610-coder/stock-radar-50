"""나스닥100 연구 매수 배지(🟢 매수(연구))의 화면 계층 테스트 (네트워크 없음).

규칙 자체(눌림 조건·지수 게이트)는 `tests/test_us_etf_elite.py`가 감사 코드로 검증한다.
여기서는 화면 계층이 (1) 판정을 그대로 옮기는지, (2) 통과하지 못한 매수를 내리는지,
(3) TIGER·SOXL을 표본 부족으로 두는지, (4) 자료가 없으면 매수를 잠그는지만 본다.
"""
import pandas as pd
import pytest

import elite_badge
import signal_badge
import us_etf_elite_audit as research
import us_research_badge as u


def _frame(n=300):
    index = pd.date_range("2023-01-02", periods=n, freq="B")
    close = pd.Series(range(n), index=index, dtype=float) + 100.0
    return pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99,
                         "Close": close, "Volume": 1000.0}, index=index)


def _index():
    return {"idx_gap200": 5.0, "idx_ret20": -2.0, "idx_ret60": -3.0,
            "idx_ma200_rising": 1.0, "bar_date": "2026-12-02"}


def _badge_frame(rows):
    shown = pd.DataFrame(rows)
    return signal_badge.badge_frame(shown)


def _with_state(badged, states, labels=None):
    view = badged.copy()
    view[u.STATE_COLUMN] = states
    view[u.JUDGE_COLUMN] = labels if labels is not None else [f"{s} · 사유" for s in states]
    return view


# --------------------------------------------------------------------------- #
# classify: 감사 판정을 그대로 옮긴다
# --------------------------------------------------------------------------- #
def test_classify_maps_a_pass_to_the_research_badge(monkeypatch):
    monkeypatch.setattr(research, "classify_latest",
                        lambda *a, **k: {"signal": True, "reason": "정예 조건 충족",
                                         "close": 101.0, "rsi": 51.0, "ma20_gap": -2.0})
    result = u.classify(_frame(), _index(), "AAPL")
    assert result["state"] == u.PASSED
    assert "55%" in result["label"] and "연구" in result["label"]
    assert result["facts"]["rsi"] == 51.0


def test_classify_maps_a_fail_with_the_audit_reason(monkeypatch):
    monkeypatch.setattr(research, "classify_latest",
                        lambda *a, **k: {"signal": False, "reason": "진입 트리거(dip20) 미충족"})
    result = u.classify(_frame(), _index(), "AAPL")
    assert result["state"] == u.FAILED
    assert "dip20" in result["label"]


def test_classify_failure_is_a_lock_not_a_pass(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("model exploded")
    monkeypatch.setattr(research, "classify_latest", boom)
    result = u.classify(_frame(), _index(), "AAPL")
    assert result["state"] == u.NO_DATA


def test_classify_without_the_index_row_locks(monkeypatch):
    called = []
    monkeypatch.setattr(research, "classify_latest", lambda *a, **k: called.append(1) or {})
    result = u.classify(_frame(), {}, "AAPL")
    assert result["state"] == u.NO_DATA
    assert called == []
    assert "QQQ" in result["label"]


def test_classify_with_short_history_locks():
    result = u.classify(_frame(n=80), _index(), "CRWV")
    assert result["state"] == u.NO_DATA
    assert "가격 이력" in result["label"]


@pytest.mark.parametrize("code", ["472150", "0262B0", "SOXL", "soxl"])
def test_no_baseline_tickers_never_get_a_research_verdict(code):
    result = u.classify(_frame(), _index(), code)
    assert result["state"] == u.NO_BASELINE
    assert "표본 부족" in result["label"]


def test_cohort_status_marks_tiger_and_soxl_as_no_baseline():
    assert u.cohort_status("TIGER_ETF")["status"] == u.NO_BASELINE
    assert u.cohort_status("SOXL")["status"] == u.NO_BASELINE
    assert u.cohort_status("KOSPI")["status"] == "not_covered"


# --------------------------------------------------------------------------- #
# judge: 표 배지
# --------------------------------------------------------------------------- #
def test_pass_turns_a_buy_into_the_research_badge():
    raw = _badge_frame({"코드": ["AAPL"], "종목": ["애플"], "매매 판단": ["매수 검토"]})
    judged = u.judge(_with_state(raw, [u.PASSED]))
    assert judged[signal_badge.BADGE_COLUMN].tolist() == [signal_badge.BUY_RESEARCH]
    assert judged[u.JUDGE_COLUMN].tolist() == [f"{u.PASSED} · 사유"]


def test_pass_promotes_a_watch_row_but_not_a_sell_row():
    raw = _badge_frame({"코드": ["AAPL", "MSFT"], "종목": ["애플", "마이크로소프트"],
                        "매매 판단": ["상승 신호·매수 유보", "축소·매도 검토"]})
    judged = u.judge(_with_state(raw, [u.PASSED, u.PASSED]))
    assert judged[signal_badge.BADGE_COLUMN].tolist() == [
        signal_badge.BUY_RESEARCH, signal_badge.SELL]
    assert "매도 신호" in judged[u.JUDGE_COLUMN].iloc[1]


def test_pass_does_not_override_a_price_verification_hold():
    raw = _badge_frame({"코드": ["AAPL"], "종목": ["애플"], "매매 판단": ["시세 미검증·매수 보류"]})
    judged = u.judge(_with_state(raw, [u.PASSED]))
    assert judged[signal_badge.BADGE_COLUMN].tolist() == [signal_badge.NEUTRAL]
    assert "시세 미검증" in judged[u.JUDGE_COLUMN].iloc[0]


def test_fail_downgrades_a_buy_and_keeps_the_rest():
    raw = _badge_frame({"코드": ["AAPL", "MSFT"], "종목": ["애플", "마이크로소프트"],
                        "매매 판단": ["매수 검토", "관찰"]})
    judged = u.judge(_with_state(raw, [u.FAILED, u.FAILED]))
    assert judged[signal_badge.BADGE_COLUMN].tolist() == [
        signal_badge.WATCH, signal_badge.NEUTRAL]


def test_no_baseline_downgrades_a_buy_with_the_reason():
    raw = _badge_frame({"코드": ["SOXL"], "종목": ["SOXL"], "매매 판단": ["매수 검토"]})
    judged = u.judge(_with_state(raw, [u.NO_BASELINE]))
    assert judged[signal_badge.BADGE_COLUMN].tolist() == [signal_badge.WATCH]
    assert "표본 부족" in judged[u.JUDGE_COLUMN].iloc[0]


def test_missing_state_column_locks_every_buy():
    raw = _badge_frame({"코드": ["AAPL"], "종목": ["애플"], "매매 판단": ["매수 검토"]})
    judged = u.judge(raw)
    assert judged[signal_badge.BADGE_COLUMN].tolist() == [signal_badge.WATCH]
    assert u.NO_DATA in judged[u.JUDGE_COLUMN].iloc[0]


def test_original_frame_is_not_mutated():
    raw = _badge_frame({"코드": ["AAPL"], "종목": ["애플"], "매매 판단": ["매수 검토"]})
    before = raw.copy()
    u.judge(_with_state(raw, [u.PASSED]))
    pd.testing.assert_frame_equal(raw, before)


# --------------------------------------------------------------------------- #
# signal_badge·elite_badge 연결
# --------------------------------------------------------------------------- #
def test_research_badge_counts_as_buy_in_the_stage_layer():
    assert signal_badge.stage_of(signal_badge.BUY_RESEARCH) == signal_badge.BUY
    frame = _badge_frame({"코드": ["AAPL", "MSFT"], "종목": ["애플", "MSFT"],
                          "매매 판단": ["매수 검토", "관찰"]})
    frame[signal_badge.BADGE_COLUMN] = [signal_badge.BUY_RESEARCH, signal_badge.NEUTRAL]
    assert signal_badge.stage_counts(frame[signal_badge.BADGE_COLUMN])[signal_badge.BUY] == 1
    filtered = signal_badge.filter_stage(frame, signal_badge.BUY)
    assert filtered["코드"].tolist() == ["AAPL"]
    signal_badge.style_badges(frame.style, frame)  # 색상 계산이 죽지 않는다


def test_elite_badge_routes_the_us_market_to_the_research_layer():
    raw = _badge_frame({"코드": ["AAPL"], "종목": ["애플"], "매매 판단": ["매수 검토"]})
    snap = {"status": "missing", "fresh": False, "cohorts": {}}
    judged = elite_badge.judge(_with_state(raw, [u.PASSED]), snap, "US")
    assert judged[signal_badge.BADGE_COLUMN].tolist() == [signal_badge.BUY_RESEARCH]
    assert elite_badge.rule_text(snap, "US") == u.rule_text()


def test_caption_states_the_research_expectation_and_keeps_70pct_separate():
    text = u.rule_text()
    assert "55%" in text and "56.8%" in text and "54.5%" in text and "11건" in text
    assert "30건 미만" in text
    assert "70%" in text and "섞지 않습니다" in text
    assert "ELITE-S+UPC" in text


def test_summary_line_counts_each_state():
    line = u.summary_line([u.PASSED, u.FAILED, u.FAILED, u.NO_BASELINE])
    assert "통과 1개" in line and "미통과 2개" in line and "표본 부족 1개" in line


def test_csv_annotation_keeps_the_elite_column_out_of_the_us_export():
    frame = pd.DataFrame({"코드": ["AAPL"], "종목": ["애플"], "매매 판단": ["매수 검토"]})
    snap = {"status": "missing", "fresh": False, "cohorts": {}}
    us_out = elite_badge.annotate(frame, snap, "US")
    assert elite_badge.JUDGE_COLUMN not in us_out.columns
    kr_out = elite_badge.annotate(frame, snap, "KR")
    assert elite_badge.JUDGE_COLUMN in kr_out.columns
