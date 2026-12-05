"""표의 🟢 매수를 정예(B+D+E + S+ 4조건) 통과 종목에만 남기는지 확인하는 테스트 (네트워크 없음)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import elite_badge as e
import s_plus_pattern as sp
import signal_badge


S_PLUS_KEYS = ("near_high", "volume_strong", "inst_buy", "rsi_band")


def _elite(s_plus=True, failed=()):
    """라이브 파일의 `elite` 블록과 같은 모양(조건별 참·거짓 + 종합 판정)."""
    flags = {key: key not in failed for key in S_PLUS_KEYS}
    return {**flags, "s_plus": bool(s_plus) and not any(flags[key] is False for key in S_PLUS_KEYS),
            "missing": []}


def _row(ticker, name, accepted=True, reason=None, bar="2026-12-02", s_plus=True, failed=(),
         with_elite_payload=True):
    row = {"ticker": ticker, "name": name, "strategy": "trend_breakout",
           "signal_date": bar, "close": 1000.0, "market_regime": "RISK_ON",
           "stages": {"B": {"accepted": True, "reason": None},
                      "B+D": {"accepted": True, "reason": None},
                      "B+D+E": {"accepted": accepted, "reason": reason}}}
    if with_elite_payload:
        row["elite"] = _elite(s_plus=s_plus, failed=failed)
    return row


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


def test_us_stock_uses_the_research_layer_not_the_elite_gate():
    """미국은 B+D+E·S+ 정예 대신 나스닥100 연구 기준으로 판정한다(2026-12-03)."""
    import us_research_badge
    snap = e.snapshot(_live([_row("005930", "삼성전자")]), _summary(), now="2026-12-03")
    frame = signal_badge.badge_frame(pd.DataFrame(
        {"코드": ["AAPL", "SOXL"], "종목": ["애플", "SOXL"], "매매 판단": ["매수 검토", "매수 검토"]}))
    # 연구 판정 열이 없으면(옛 세션) 매수를 잠근다.
    locked = e.judge(frame, snap, "US")
    assert set(locked[signal_badge.BADGE_COLUMN]) == {signal_badge.WATCH}
    assert all(v.startswith(us_research_badge.NO_DATA)
               for v in locked[us_research_badge.JUDGE_COLUMN])
    # 통과 종목은 🟢 매수(연구), 기준 없는 SOXL은 🟡 관심 + 표본 부족.
    frame[us_research_badge.STATE_COLUMN] = [us_research_badge.PASSED, us_research_badge.NO_BASELINE]
    frame[us_research_badge.JUDGE_COLUMN] = ["통과", "표본 부족(기준 없음)"]
    judged = e.judge(frame, snap, "US")
    assert judged[signal_badge.BADGE_COLUMN].tolist() == [
        signal_badge.BUY_RESEARCH, signal_badge.WATCH]
    text = e.rule_text(snap, "US")
    assert "나스닥100 연구 기준" in text and "55%" in text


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


def _stage(trades, win, val_trades=0, val_win=None):
    return {"development": {"trades": trades, "win_rate_pct": win},
            "validation": {"trades": val_trades, "win_rate_pct": val_win}}


def _elite_summary():
    """감사 요약의 정예 등급 블록(실제 data/bde-latest.json 값을 축약).

    ELITE+ = S+ 4조건: 코스피 단일 26건 69.23%·5패턴 45건 66.67%,
    코스닥 단일 5건 80.0%·5패턴 16건 68.75%.
    ELITE-S+UPC: 코스피 31건 74.19%·코스닥 11건 72.73%.
    """
    def scopes(single, pooled):
        return {"single_variant": {"label": "trend_breakout", "stages": single},
                "pooled_family": {"label": "5패턴", "stages": pooled}}

    return {"cohorts": {"KOSPI": {"instruments": [{"ticker": "005930"}]},
                        "KOSDAQ": {"instruments": [{"ticker": "196170"}]}},
            "elite": {"cohorts": {
                "KOSPI": {"scopes": scopes(
                    {"ELITE+": _stage(26, 69.23, 5, 80.0),
                     "ELITE-S+UPC": _stage(21, 71.43, 5, 80.0)},
                    {"ELITE+": _stage(45, 66.67, 5, 80.0),
                     "ELITE-S+UPC": _stage(31, 74.19, 5, 80.0)})},
                "KOSDAQ": {"scopes": scopes(
                    {"ELITE+": _stage(5, 80.0), "ELITE-S+UPC": _stage(3, 66.67)},
                    {"ELITE+": _stage(16, 68.75), "ELITE-S+UPC": _stage(11, 72.73)})}}}}


def test_cohort_notes_name_both_cohorts_and_the_market():
    """라이브 검사 대상(코스피 100·코스닥 100)으로 판정하고, 시장별로 자기 코호트를 말한다."""
    snap = e.snapshot(_live(), _summary(), now="2026-12-03")
    kr, kq = e.rule_text(snap, "KR"), e.rule_text(snap, "KQ")
    assert "코스피 100종목" in kr and "감사 표본은 코스피 30종목" in kr
    assert "코스닥 100종목" in kq and "감사 표본은 코스닥 30종목" in kq
    # 200종목 화면에 남으면 안 되는 60종목 기준 문구.
    assert "60종목" not in kr and "60종목" not in kq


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
    assert "코스닥 검증 표본 0건" in text
    # 한 코호트만 있으면 합산을 만들지 않는다.
    only = {"cohorts": {"KOSPI": elite["cohorts"]["KOSPI"]}}
    assert bd.elite_pool_line(only) == ""


# ── S+ 정예 4조건: 표의 🟢 매수는 B+D+E와 S+를 모두 통과해야 한다 ────────────────────────
def _badges(judged):
    return dict(zip(judged["코드"], judged[signal_badge.BADGE_COLUMN]))


def test_bde_pass_without_s_plus_falls_back_to_watch_with_reason():
    row = _row("005930", "삼성전자", s_plus=False, failed=("volume_strong", "rsi_band"))
    snap = e.snapshot(_live([row]), _summary(), now="2026-12-03")
    state, reason = e.verdict(snap, "KR", "005930")
    assert state == e.NOT_PASSED
    assert "S+ 조건 미달" in reason
    assert "거래량 20일평균 2.0배" in reason and "RSI 50~68" in reason
    assert "60일 고점" not in reason          # 통과한 조건은 사유에 넣지 않는다
    judged = e.judge(_frames(), snap, "KR")
    assert _badges(judged)["005930"] == signal_badge.WATCH
    assert str(judged.loc[judged["코드"] == "005930", e.JUDGE_COLUMN].item()).startswith(e.NOT_PASSED)


def test_bde_plus_s_plus_keeps_buy_badge():
    row = _row("005930", "삼성전자", s_plus=True)
    snap = e.snapshot(_live([row]), _summary(), now="2026-12-03")
    assert e.verdict(snap, "KR", "005930")[0] == e.PASSED
    assert _badges(e.judge(_frames(), snap, "KR"))["005930"] == signal_badge.BUY


@pytest.mark.parametrize("failed_key", S_PLUS_KEYS)
def test_each_s_plus_condition_alone_blocks_buy(failed_key):
    row = _row("005930", "삼성전자", s_plus=True, failed=(failed_key,))
    snap = e.snapshot(_live([row]), _summary(), now="2026-12-03")
    state, reason = e.verdict(snap, "KR", "005930")
    assert state == e.NOT_PASSED
    label = dict(sp.CONDITIONS)[failed_key]
    assert label in reason
    assert _badges(e.judge(_frames(), snap, "KR"))["005930"] == signal_badge.WATCH


def test_missing_s_plus_payload_locks_buy_badge():
    """옛 라이브 파일(S+ 지표 없음)은 결측으로 보고 🟢 매수를 주지 않는다."""
    row = _row("005930", "삼성전자", with_elite_payload=False)
    snap = e.snapshot(_live([row]), _summary(), now="2026-12-03")
    state, reason = e.verdict(snap, "KR", "005930")
    assert state == e.NOT_PASSED and reason == e.S_PLUS_MISSING_TEXT
    assert _badges(e.judge(_frames(), snap, "KR"))["005930"] == signal_badge.WATCH


def test_s_plus_rule_text_names_four_conditions_and_grade_sizes():
    snap = e.snapshot(_live(), _elite_summary(), now="2026-12-03")
    line = e.rule_text(snap, "KR")
    for token in ("60일 고점 -3% 이내", "거래량 20일평균 2.0배",
                  "기관 5일 순매수>0", "RSI 50~68"):
        assert token in line, token
    assert "코스피 45건 66.7%(5패턴 합산)" in line
    assert "코스닥 16건 68.8%(5패턴 합산)" in line
    assert "검증: 코스피 5건 80.0% · 코스닥 0건" in line
    assert "합산 42건 73.8%" in line           # 그 위 등급 ELITE-S+UPC는 따로 구분
    assert "더 좁습니다" in line


def test_s_plus_stats_use_the_five_pattern_pooled_scope():
    """라이브 원신호가 5패턴 합산이므로 과거 성적도 같은 pooled_family를 쓴다."""
    stats = e._s_plus_stats(_elite_summary())
    assert stats["KOSPI"]["scope"] == "pooled_family" and stats["KOSPI"]["trades"] == 45
    assert stats["KOSDAQ"]["scope"] == "pooled_family" and stats["KOSDAQ"]["trades"] == 16
    # 5패턴 값이 없으면 단일전략으로 대체한다(추정하지 않음).
    only_single = {"elite": {"cohorts": {"KOSPI": {
        "scopes": _elite_summary()["elite"]["cohorts"]["KOSPI"]["scopes"]}}}}
    only_single["elite"]["cohorts"]["KOSPI"]["scopes"].pop("pooled_family")
    fallback = e._s_plus_stats(only_single)
    assert fallback["KOSPI"]["scope"] == "single_variant" and fallback["KOSPI"]["trades"] == 26


def test_s_plus_line_is_silent_without_audit_evidence():
    assert e.s_plus_grade_line({}) == ""
    assert e.snapshot(_live(), {"cohorts": {}}, now="2026-12-03")["s_plus"] == {}
    assert "S+ 정예 4조건(감사" not in e.rule_text(e.snapshot(_live(), {"cohorts": {}},
                                                             now="2026-12-03"), "KR")


def test_live_s_plus_matches_audit_definition():
    """s_plus_pattern의 4조건이 감사 elite_filter_audit.elite_flags와 같은 판정을 낸다."""
    import elite_filter_audit as audit
    assert sp.NEAR_HIGH_MAX_PCT == audit.NEAR_HIGH_MAX_PCT
    assert sp.VOLUME_RATIO_MIN == audit.VOLUME_RATIO_MIN
    assert sp.VOLUME_RATIO_STRONG == audit.VOLUME_RATIO_STRONG
    assert (sp.RSI_MIN, sp.RSI_MAX) == (audit.RSI_MIN, audit.RSI_MAX)
    rng = np.random.default_rng(7)
    for _ in range(200):
        row = {"elite_dist_from_60d_high_pct": float(rng.uniform(-12, 0)),
               "elite_volume_ratio": float(rng.uniform(0.5, 3.0)),
               "flow_inst_5d_to_turnover": float(rng.uniform(-0.2, 0.2)),
               "signal_rsi": float(rng.uniform(30, 85))}
        live = sp.measure(dist_from_60d_high_pct=row["elite_dist_from_60d_high_pct"],
                          volume_ratio=row["elite_volume_ratio"],
                          inst_5d_to_turnover=row["flow_inst_5d_to_turnover"],
                          rsi=row["signal_rsi"])
        assert live["s_plus"] == audit.elite_flags(row)["elite_plus"]
    # 결측은 양쪽 모두 미달(0으로 채우지 않는다).
    assert sp.measure()["s_plus"] is False
    assert audit.elite_flags({})["elite_plus"] is False


def test_measure_frame_reads_signal_day_geometry_and_flow():
    dates = pd.bdate_range("2026-06-01", periods=100)
    close = np.full(100, 100.0)
    close[-1] = 99.5                      # 60일 고점 대비 -0.5% (조건 안)
    volume = np.full(100, 1000.0)
    volume[-1] = 2500.0                   # 20일 평균의 2.5배
    frame = pd.DataFrame({"Close": close, "Volume": volume, "RSI": np.full(100, 60.0)},
                         index=dates)
    flow = pd.DataFrame({"institution_net_shares": np.full(100, 500.0)}, index=dates)
    elite = sp.measure_frame(frame, 99, flow)
    assert elite["s_plus"] is True
    assert elite["volume_ratio"] == pytest.approx(2.5)
    assert elite["near_high"] is True and elite["inst_buy"] is True

    # 수급 원천이 없으면 기관 조건은 결측 → S+ 불가.
    no_flow = sp.measure_frame(frame, 99, None)
    assert no_flow["inst_buy"] is False and no_flow["s_plus"] is False
    assert "inst_buy" in no_flow["missing"]

    # 거래량이 1.9배로 2.0배 미달이면 S+ 불가.
    volume[-1] = 1900.0
    weak = sp.measure_frame(pd.DataFrame({"Close": close, "Volume": volume,
                                          "RSI": np.full(100, 60.0)}, index=dates), 99, flow)
    assert weak["volume_strong"] is False and weak["s_plus"] is False
    assert "거래량 20일평균 2.0배" in sp.failed_text(weak)


def test_live_row_carries_s_plus_payload_for_today_signal():
    import live_screen as ls
    dates = pd.bdate_range("2026-01-01", periods=140)
    close = np.linspace(80.0, 100.0, 140)
    frame = pd.DataFrame({"Close": close, "High": close * 1.01,
                          "Volume": np.r_[np.full(139, 1000.0), 2400.0]}, index=dates)
    x = pd.DataFrame({"Close": close, "High": close * 1.01,
                      "ATR": np.full(140, 2.0), "RSI": np.full(140, 60.0),
                      "ADX": np.full(140, 25.0), "MA200": np.full(140, 90.0),
                      "Volume": frame["Volume"]}, index=dates)
    flow = pd.DataFrame({"institution_net_shares": np.full(140, 1000.0)}, index=dates)
    row = ls._row("005930", "KOSPI", "trend_breakout", 139, x, frame, {"features": {}},
                  {}, {}, {}, flow_frame=flow)
    assert row["elite"]["s_plus"] is True
    assert row["elite"]["volume_ratio"] == pytest.approx(2.4)
    # flow_frame을 넘기지 않으면 기관 조건 결측으로 S+는 잠긴다.
    no_flow = ls._row("005930", "KOSPI", "trend_breakout", 139, x, frame, {"features": {}},
                      {}, {}, {})
    assert no_flow["elite"]["s_plus"] is False


def test_tiger_covered_call_rows_name_the_missing_research_baseline():
    """코스피 표의 TIGER 커버드콜 2종은 별도 연구 기준이 없다는 것도 함께 적는다."""
    snap = e.snapshot(_live(), _summary(), now="2026-12-03")
    state, reason = e.verdict(snap, "KR", "472150")
    assert state == e.NOT_PASSED
    assert "표본 부족" in reason
    # 코스피 일반 종목에는 그 꼬리말이 붙지 않는다.
    assert "표본 부족" not in e.verdict(snap, "KR", "005930")[1]
