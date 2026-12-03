"""표의 🟢 매수를 정예(B+D+E) 통과 종목에만 남기는지 확인하는 테스트 (네트워크 없음)."""
import json
from pathlib import Path

import pandas as pd
import pytest

import elite_badge as e
import signal_badge


def _row(ticker, name, accepted=True, reason=None, bar="2026-12-02"):
    return {"ticker": ticker, "name": name, "strategy": "trend_breakout",
            "signal_date": bar, "close": 1000.0, "market_regime": "RISK_ON",
            "stages": {"B": {"accepted": True, "reason": None},
                       "B+D": {"accepted": True, "reason": None},
                       "B+D+E": {"accepted": accepted, "reason": reason}}}


def _live(kospi_rows=(), kosdaq_rows=(), bar="2026-12-02"):
    return {"signal_bar_date": bar, "cohorts": {
        "KOSPI": {"signal_bar_date": bar, "selected_label": "B+D+E",
                  "counts_by_stage": {"B+D+E": len(kospi_rows)},
                  "today_signals": list(kospi_rows),
                  "diagnostics": {"market_regime": "RISK_OFF" if not kospi_rows else "RISK_ON"}},
        "KOSDAQ": {"signal_bar_date": bar, "selected_label": "D",
                   "counts_by_stage": {"B+D+E": len(kosdaq_rows)},
                   "today_signals": list(kosdaq_rows),
                   "diagnostics": {"market_regime": "RISK_ON"}},
        "TIGER_ETF": {"signal_bar_date": bar, "selected_label": "A", "counts_by_stage": {"B+D+E": 0},
                      "today_signals": [], "diagnostics": {"market_regime": "RISK_ON"}},
        "SOXL": {"signal_bar_date": bar, "selected_label": "A", "counts_by_stage": {"B+D+E": 0},
                 "today_signals": [], "diagnostics": {"market_regime": "RISK_ON"}},
    }}


def _summary(kospi=("005930", "373220"), kosdaq=("196170",)):
    return {"cohorts": {"KOSPI": {"instruments": [{"ticker": t} for t in kospi]},
                        "KOSDAQ": {"instruments": [{"ticker": t} for t in kosdaq]},
                        "TIGER_ETF": {"instruments": [{"ticker": "472150"}, {"ticker": "0262B0"}]},
                        "SOXL": {"instruments": [{"ticker": "SOXL"}]}}}


def _frames():
    shown = pd.DataFrame({"코드": ["005930", "373220"], "종목": ["삼성전자", "LG에너지솔루션"],
                          "매매 판단": ["매수 검토", "강한 매수 검토"]})
    return signal_badge.badge_frame(shown)


def test_snapshot_marks_passed_ticker_and_bar_date():
    snap = e.snapshot(_live([_row("005930", "삼성전자")]), _summary(), now="2026-12-03 12:00")
    assert snap["status"] == "ok" and snap["bar_date"] == "2026-12-02"
    assert snap["age_days"] == 1 and snap["fresh"] is True
    assert "005930" in snap["cohorts"]["KOSPI"]["passed"]
    assert e.verdict(snap, "KR", "005930")[0] == e.PASSED


def test_rejected_ticker_carries_reason():
    row = _row("005930", "삼성전자", accepted=False, reason="MARKET_REGIME_RISK_OFF")
    snap = e.snapshot(_live([row]), _summary(), now="2026-12-03")
    state, text = e.verdict(snap, "KR", "005930")
    assert state == e.NOT_PASSED
    assert "RISK_OFF" in text


def test_risk_off_zero_candidates_downgrades_every_buy(monkeypatch):
    snap = e.snapshot(_live(), _summary(), now="2026-12-03")
    judged = e.judge(_frames(), snap, "KR")
    assert set(judged[signal_badge.BADGE_COLUMN]) == {signal_badge.WATCH}
    assert all(v.startswith(e.NOT_PASSED) for v in judged[e.JUDGE_COLUMN])


def test_only_elite_ticker_keeps_buy_badge():
    snap = e.snapshot(_live([_row("005930", "삼성전자")]), _summary(), now="2026-12-03")
    raw = _frames()
    judged = e.judge(raw, snap, "KR")
    by_code = dict(zip(judged["코드"], judged[signal_badge.BADGE_COLUMN]))
    assert by_code["005930"] == signal_badge.BUY
    assert by_code["373220"] == signal_badge.WATCH
    # 원신호는 그대로 남는다(배지 옆 상세 열, CSV 원본).
    assert dict(zip(raw["코드"], raw[signal_badge.DETAIL_COLUMN])) == {
        "005930": "매수 검토", "373220": "강한 매수 검토"}
    assert dict(zip(judged["코드"], judged[signal_badge.DETAIL_COLUMN])) == {
        "005930": "매수 검토", "373220": "강한 매수 검토"}
    assert "통과" in dict(zip(judged["코드"], judged[e.JUDGE_COLUMN]))["005930"]
    assert e.regressed_count(raw, judged) == 1


def test_judge_does_not_touch_original_frame_and_keeps_other_stages():
    frame = pd.DataFrame({"코드": ["005930", "196170"], "종목": ["삼성전자", "알테오젠"],
                          "매매 판단": ["매수 검토", "관찰"]})
    badge = signal_badge.badge_frame(frame)
    before = badge.copy(deep=True)
    snap = e.snapshot(_live([_row("005930", "삼성전자")]), _summary(), now="2026-12-03")
    judged = e.judge(badge, snap, "KR")
    pd.testing.assert_frame_equal(badge, before)
    assert judged.loc[judged["코드"] == "196170", signal_badge.BADGE_COLUMN].item() == signal_badge.NEUTRAL
    assert judged.loc[judged["코드"] == "005930", signal_badge.BADGE_COLUMN].item() == signal_badge.BUY


def test_stale_live_file_locks_buy_badge():
    snap = e.snapshot(_live([_row("005930", "삼성전자")]), _summary(), now="2026-12-11")
    assert snap["fresh"] is False
    judged = e.judge(_frames(), snap, "KR")
    assert signal_badge.BUY not in set(judged[signal_badge.BADGE_COLUMN])
    assert "잠갔습니다" in e.rule_text(snap, "KR")


def test_missing_live_file_locks_buy_badge():
    snap = e.snapshot(None, None, now="2026-12-03")
    assert snap["status"] == "missing"
    judged = e.judge(_frames(), snap, "KR")
    assert signal_badge.BUY not in set(judged[signal_badge.BADGE_COLUMN])
    assert e.verdict(snap, "KR", "005930")[0] == e.NOT_EVALUATED


def test_us_stock_is_not_elite_evaluated():
    snap = e.snapshot(_live([_row("005930", "삼성전자")]), _summary(), now="2026-12-03")
    frame = signal_badge.badge_frame(pd.DataFrame(
        {"코드": ["AAPL", "SOXL"], "종목": ["애플", "SOXL"], "매매 판단": ["매수 검토", "매수 검토"]}))
    judged = e.judge(frame, snap, "US")
    assert set(judged[signal_badge.BADGE_COLUMN]) == {signal_badge.WATCH}
    assert all(v.startswith(e.NOT_EVALUATED) for v in judged[e.JUDGE_COLUMN])
    assert "미국" in e.rule_text(snap, "US")


def test_kosdaq_cohort_passes_its_own_ticker():
    row = _row("196170", "알테오젠")
    snap = e.snapshot(_live(kosdaq_rows=[row]), _summary(), now="2026-12-03")
    assert e.verdict(snap, "KQ", "196170")[0] == e.PASSED
    # 코스피 종목이 코스닥 판정으로 통과하지는 않는다.
    assert e.verdict(snap, "KQ", "005930")[0] == e.NOT_EVALUATED


def test_numeric_code_matches_zero_padded_ticker():
    snap = e.snapshot(_live([_row("005930", "삼성전자")]), _summary(), now="2026-12-03")
    assert e.code_of(5930) == "005930"
    assert e.code_of("005930") == "005930"
    assert e.verdict(snap, "KR", 5930)[0] == e.PASSED


def test_passed_count_uses_market_cohorts():
    snap = e.snapshot(_live([_row("005930", "삼성전자")]), _summary(), now="2026-12-03")
    assert e.passed_count(snap, "KR", ["005930", "373220", "AAPL"]) == 1
    assert e.passed_count(snap, "US", ["005930"]) == 0


def test_annotate_adds_verdict_to_raw_rows_without_touching_signal():
    snap = e.snapshot(_live([_row("005930", "삼성전자")]), _summary(), now="2026-12-03")
    raw = pd.DataFrame({"코드": ["005930", "373220"], "종목": ["삼성전자", "LG에너지솔루션"],
                        "매매 판단": ["매수 검토", "매수 검토"]})
    csv_view = e.annotate(raw, snap, "KR")
    assert list(csv_view["매매 판단"]) == ["매수 검토", "매수 검토"]
    labels = dict(zip(csv_view["코드"], csv_view[e.JUDGE_COLUMN]))
    assert labels["005930"].startswith(e.PASSED)
    assert labels["373220"].startswith(e.NOT_PASSED)
    assert e.JUDGE_COLUMN not in raw.columns


def test_real_repo_files_parse():
    """저장소에 커밋된 실제 B+D+E 파일에서도 정예 집합을 만든다(네트워크 없음)."""
    live_path = Path("data/live-candidates-latest.json")
    summary_path = Path("data/bde-latest.json")
    if not live_path.exists():
        pytest.skip("live candidates 파일 없음")
    live = json.loads(live_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else None
    snap = e.snapshot(live, summary)
    assert snap["status"] == "ok"
    assert set(snap["cohorts"]) >= {"KOSPI", "KOSDAQ"}
    for cohort, block in snap["cohorts"].items():
        assert block["passed"].keys() <= set(block["instruments"]) | set(block["reasons"]), cohort


def _elite_summary():
    """감사 요약의 정예 등급 블록(코스피 31건 74.19% · 코스닥 11건 72.73%)."""
    def stages(trades, win, val_trades, val_win):
        return {"pooled_family": {"stages": {"ELITE-S+UPC": {
            "development": {"trades": trades, "win_rate_pct": win},
            "validation": {"trades": val_trades, "win_rate_pct": val_win}}}}}
    return {"cohorts": {"KOSPI": {"instruments": [{"ticker": "005930"}]},
                        "KOSDAQ": {"instruments": [{"ticker": "196170"}]}},
            "elite": {"cohorts": {"KOSPI": {"scopes": stages(31, 74.19, 5, 80.0)},
                                  "KOSDAQ": {"scopes": stages(11, 72.73, 0, None)}}}}


def test_cohort_notes_name_both_cohorts_and_the_market():
    """코스피·코스닥 모두 감사 코호트로 판정하고, 시장별로 자기 코호트를 말한다."""
    snap = e.snapshot(_live(), _summary(), now="2026-12-03")
    kr, kq = e.rule_text(snap, "KR"), e.rule_text(snap, "KQ")
    assert "코스피 30 + 코스닥 30" in kr and "코스피 30종목에서" in kr
    assert "코스피 30 + 코스닥 30" in kq and "코스닥 30종목에서" in kq


def test_grade_line_pools_kospi_and_kosdaq_elite():
    snap = e.snapshot(_live(), _elite_summary(), now="2026-12-03")
    assert snap["grades"]["KOSPI"]["trades"] == 31
    assert snap["grades"]["KOSDAQ"]["validation_trades"] == 0
    line = e.rule_text(snap, "KQ")
    assert "코스피 31건 74.2%" in line
    assert "코스닥 11건 72.7%" in line
    assert "합산 42건 73.8%" in line            # 42건 중 31건 승 = 73.809…%
    assert "검증: 코스피 5건 80.0% · 코스닥 0건" in line


def test_grade_line_skips_missing_evidence_instead_of_guessing():
    assert e.grade_line({}) == ""
    snap = e.snapshot(_live(), {"cohorts": {}}, now="2026-12-03")
    assert snap["grades"] == {}
    assert "ELITE-S+UPC 과거" not in e.rule_text(snap, "KR")


def test_pool_line_sums_cohorts_and_flags_thin_kosdaq_validation():
    import bde_dashboard as bd
    elite = {"cohorts": {"KOSPI": {"scopes": _elite_summary()["elite"]["cohorts"]["KOSPI"]["scopes"]},
                         "KOSDAQ": {"scopes": _elite_summary()["elite"]["cohorts"]["KOSDAQ"]["scopes"]}}}
    text = bd.elite_pool_line(elite)
    assert "개발 42건 73.8%" in text and "검증 5건 80.0%" in text
    assert "코스닥 정예 검증 표본 0건" in text
    # 한 코호트만 있으면 합산을 만들지 않는다.
    only = {"cohorts": {"KOSPI": elite["cohorts"]["KOSPI"]}}
    assert bd.elite_pool_line(only) == ""
