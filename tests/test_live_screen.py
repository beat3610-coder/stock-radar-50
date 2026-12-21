import json
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

import live_screen as ls
from market_context import build_market_context


@pytest.fixture(autouse=True)
def _agree_quotes(monkeypatch):
    """기본은 보조 종가 일치로 고정한다(네트워크 없음). 교차검증 테스트에서 다시 덮어쓴다."""
    monkeypatch.setattr(ls, "verify_close",
                        lambda code, market, bar_date, close, source: {
                            "status": "agree", "difference_pct": 0.0,
                            "reason": "fixture", "secondary_close": close})


def _summary():
    return {
        "schema_version": 1,
        "generated_utc": "2026-11-26T07:41:35+00:00",
        "source": {"report_created_utc": "2026-11-25T14:35:29+00:00", "sample_start": "2016-01-01"},
        "stage_order": ["A", "B", "B+D", "C", "D", "B+D+E"],
        "stage_labels": {"A": "legacy_only", "B": "legacy_risk_off_hard_gate",
                         "B+D": "legacy_risk_off_disclosure", "C": "legacy_risk_off_trend_filter",
                         "D": "legacy_risk_off_trend_disclosure",
                         "B+D+E": "legacy_risk_off_disclosure_earnings"},
        "cohorts": {
            "KOSPI": {
                "selected_policy": {"label": "B+D+E"},
                "legacy_variant": "trend_breakout",
                "stage_params": {
                    "A": {"stage": "legacy_only", "params": {}},
                    "B": {"stage": "legacy_risk_off_hard_gate", "params": {"rule": "x"}},
                    "B+D": {"stage": "legacy_risk_off_disclosure",
                            "params": {"disclosure_bad_60d_max": 0,
                                       "disclosure_periodic_days_since_floor": 20}},
                    "B+D+E": {"stage": "legacy_risk_off_disclosure_earnings",
                              "params": {"disclosure_bad_60d_max": 0,
                                         "disclosure_periodic_days_since_floor": 20,
                                         "opm_min": 0}},
                },
                "instruments": [{"ticker": "005930", "name": "삼성전자"}],
            }
        },
    }


def _row(**overrides):
    row = {"market_regime": "RISK_ON", "disclosure_bad_60d": 0.0,
           "disclosure_periodic_days_since": 30.0, "market_ma200_gap_pct": -3.0,
           "signal_trend_200_pct": 5.0, "relative_strength_60d_pct": 2.0,
           "signal_volatility_20d_pct": 1.5, "earnings_data_available": 1,
           "earnings_momentum": 12.0, "op_yoy_pct": 8.0, "opm_pct": 6.0}
    row.update(overrides)
    return row


def test_load_config_reads_gate_parameters_from_summary(tmp_path):
    path = tmp_path / "bde-latest.json"
    path.write_text(json.dumps(_summary()), encoding="utf-8")
    config = ls.load_config(path)
    assert config["sample_start"] == "2016-01-01"
    assert config["stage_labels"]["B+D+E"] == "legacy_risk_off_disclosure_earnings"
    assert config["cohorts"]["KOSPI"]["legacy_variant"] == "trend_breakout"
    assert config["cohorts"]["KOSPI"]["stage_params"]["B+D"]["disclosure_periodic_days_since_floor"] == 20


def test_load_config_refuses_missing_summary(tmp_path):
    with pytest.raises(SystemExit):
        ls.load_config(tmp_path / "absent.json")


def test_stage_decisions_use_audit_gate_and_never_relax_it():
    summary = _summary()
    labels = summary["stage_labels"]
    params = {label: entry["params"] for label, entry in summary["cohorts"]["KOSPI"]["stage_params"].items()}
    decisions = ls._stage_decisions(_row(), summary["stage_order"], labels, params)
    assert decisions["A"]["accepted"] is True
    assert decisions["B+D"]["accepted"] is True
    assert decisions["B+D+E"]["accepted"] is True

    blocked = ls._stage_decisions(_row(market_regime="RISK_OFF"), summary["stage_order"], labels, params)
    for label in ("B", "B+D", "C", "D", "B+D+E"):
        assert blocked[label]["accepted"] is False
        assert blocked[label]["reason"] == "MARKET_REGIME_RISK_OFF"

    recent_report = ls._stage_decisions(_row(disclosure_periodic_days_since=6),
                                        summary["stage_order"], labels, params)
    assert recent_report["B+D"]["reason"] == "PERIODIC_REPORT_TOO_RECENT"
    assert recent_report["B+D+E"]["reason"] == "PERIODIC_REPORT_TOO_RECENT"


def test_earnings_abstain_does_not_reject_but_is_visible():
    summary = _summary()
    labels = summary["stage_labels"]
    params = {label: entry["params"] for label, entry in
              summary["cohorts"]["KOSPI"]["stage_params"].items()}
    row = _row(earnings_data_available=0, earnings_momentum=None, op_yoy_pct=None, opm_pct=None)
    decisions = ls._stage_decisions(row, summary["stage_order"], labels, params)
    # 감사 정책상 실적 미확보는 탈락이 아니라 보류(ABSTAIN)다.
    assert decisions["B+D+E"]["accepted"] is True
    rejected = ls._stage_decisions(_row(opm_pct=-4.0), summary["stage_order"], labels, params)
    assert rejected["B+D+E"]["accepted"] is False
    assert rejected["B+D+E"]["reason"] == "EARNINGS_THRESHOLD_NOT_MET"


def test_plan_levels_keep_stop_below_close_and_target_above():
    stop, take = ls._plan_levels(10000.0, 300.0, "trend_breakout")
    assert stop < 10000.0 <= take
    assert stop >= 10000.0 * 0.905 - 1e-6
    fallback_stop, fallback_take = ls._plan_levels(10000.0, 300.0, "unknown_variant")
    assert fallback_stop < 10000.0 < fallback_take


def test_status_reports_missing_and_written_files(tmp_path):
    missing = tmp_path / "none.json"
    assert ls.status(missing) == 1
    written = tmp_path / "live.json"
    written.write_text(json.dumps({"generated_at_kst": "2026-11-26 17:00:00+09:00",
                                   "signal_bar_date": "2026-11-26",
                                   "cohorts": {"KOSPI": {"counts_by_stage": {"A": 0},
                                                         "raw_signal_n": 0}},
                                   "notes": ["research only"]}), encoding="utf-8")
    assert ls.status(written) == 0


def test_market_cohort_mapping_matches_the_audit():
    assert ls.MARKET == {"KOSPI": "KR", "KOSDAQ": "KQ", "TIGER_ETF": "KR", "SOXL": "US"}


# --------------------------------------------------------------------------- #
# 라이브 검사 대상: 코스피 100 · 코스닥 100
# --------------------------------------------------------------------------- #
def _universe_rows(n=100):
    return {"KOSPI": [{"ticker": f"{i:06d}", "name": f"코스피{i}"} for i in range(1, n + 1)],
            "KOSDAQ": [{"ticker": f"{i:06d}", "name": f"코스닥{i}"} for i in range(n + 1, 2 * n + 1)]}


def test_apply_live_universe_swaps_in_top100_and_keeps_gate_parameters(tmp_path):
    path = tmp_path / "bde-latest.json"
    path.write_text(json.dumps(_summary()), encoding="utf-8")
    config = ls.load_config(path)
    before = json.loads(json.dumps(config, default=str))
    source = ls.apply_live_universe(config, rows=_universe_rows(), source={"KOSPI": "x"})
    assert source == {"KOSPI": "x"}
    assert [row["ticker"] for row in config["cohorts"]["KOSPI"]["instruments"]] == [f"{i:06d}" for i in range(1, 101)]
    assert len(config["cohorts"]["KOSDAQ"]["instruments"]) == 100
    # 게이트 파라미터·단계 정의·종목명 이외 정보는 감사 요약 그대로다.
    assert config["cohorts"]["KOSPI"]["stage_params"] == before["cohorts"]["KOSPI"]["stage_params"]
    assert config["cohorts"]["KOSPI"]["selected_label"] == before["cohorts"]["KOSPI"]["selected_label"]
    assert config["cohorts"]["KOSPI"]["legacy_variant"] == before["cohorts"]["KOSPI"]["legacy_variant"]


def test_apply_live_universe_stops_instead_of_shrinking_to_63(tmp_path):
    path = tmp_path / "bde-latest.json"
    path.write_text(json.dumps(_summary()), encoding="utf-8")
    config = ls.load_config(path)
    rows = _universe_rows()
    rows["KOSDAQ"] = rows["KOSDAQ"][:99]
    with pytest.raises(SystemExit):
        ls.apply_live_universe(config, rows=rows)


def test_live_universe_drops_mandatory_etfs_from_the_kospi_bucket(monkeypatch):
    import universe as u
    rows = [("005930", "삼성전자", "KR", "업종"), ("018260", "삼성에스디에스", "KR", "업종")] + [
        (f"{i:06d}", f"종목{i}", "KR", "업종") for i in range(1000, 1098)]
    rows += [("472150", "TIGER 배당커버드콜액티브", "KR", "ETF"),
             ("0262B0", "TIGER 200커버드콜액티브", "KR", "ETF")]
    monkeypatch.setattr(u, "get_universe", lambda include_us=True: {
        "KR": rows, "KQ": [(f"{i:06d}", f"코스닥{i}", "KQ", "업종") for i in range(2000, 2100)],
        "KR_source": "코스피 시총순", "KQ_source": "코스닥 시총순",
        "KR_error": None, "KQ_error": None})
    universe_rows, source = ls.live_universe()
    assert len(universe_rows["KOSPI"]) == 100
    assert len(universe_rows["KOSDAQ"]) == 100
    assert {(row["ticker"] for row in universe_rows["KOSPI"])}.isdisjoint({"472150", "0262B0"})
    assert "018260" in {row["ticker"] for row in universe_rows["KOSPI"]}
    assert source["KOSPI"] == "코스피 시총순" and source["KOSDAQ"] == "코스닥 시총순"
    assert source["resolved_on"] == str(pd.Timestamp.now(tz="Asia/Seoul").date())


def _price_frame(periods=300, end="2026-12-01", seed=3):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=end, periods=periods)
    close = np.maximum(10000 + np.cumsum(rng.normal(0, 60, periods)), 1000.0)
    return pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99,
                         "Close": close, "Volume": rng.integers(100000, 500000, periods).astype(float)},
                        index=dates)


def _flow_frame(price, sessions=40):
    dates = price.index[-sessions:]
    return pd.DataFrame({"foreign_net_shares": np.linspace(-1000, 4000, sessions),
                         "institution_net_shares": np.linspace(2000, -500, sessions)}, index=dates)


def test_collect_flow_frames_loads_a_recent_window_for_the_live_context():
    price = _price_frame()
    calls = []
    fetcher_kwargs = {}

    def fake_fetch(ticker, *, start_date, **kwargs):
        calls.append((ticker, start_date))
        fetcher_kwargs.update(kwargs)
        return _flow_frame(price), "fake naver flow"

    flows, diag = ls._collect_flow_frames({"005930": price}, fetcher=fake_fetch)
    assert diag["requested"] == 1 and diag["available"] == 1 and diag["errors"] == []
    expected_start = (pd.Timestamp(price.index[-1]).normalize()
                      - timedelta(days=ls.FLOW_WINDOW_DAYS)).date()
    assert calls == [("005930", str(expected_start))]
    assert fetcher_kwargs == {"max_stale_days": ls.FLOW_MAX_STALE_DAYS}
    context = build_market_context({"005930": price}, {}, "KOSPI", flows)
    row = context["features"]["005930"][str(pd.Timestamp(price.index[-1]).date())]
    # 감사와 같은 수급 피처가 라이브 경로에서도 실제 값으로 채워진다.
    assert row["flow_data_available"] == 1.0
    assert np.isfinite(row["foreign_flow_20d_to_turnover"])
    assert np.isfinite(row["institution_flow_20d_to_turnover"])
    assert np.isfinite(row["foreign_flow_5d_to_turnover"])
    assert np.isfinite(row["foreign_buy_streak"])


def test_collect_flow_frames_fails_open_and_leaves_flow_features_missing():
    price = _price_frame()

    def boom(ticker, *, start_date, **kwargs):
        raise RuntimeError("naver flow unavailable")

    flows, diag = ls._collect_flow_frames({"005930": price}, fetcher=boom)
    assert flows == {}
    assert diag["requested"] == 1 and diag["available"] == 0
    assert diag["errors"] == [{"ticker": "005930", "error": "naver flow unavailable"}]
    context = build_market_context({"005930": price}, {}, "KOSPI", flows)
    row = context["features"]["005930"][str(pd.Timestamp(price.index[-1]).date())]
    # 실패는 0으로 채우지 않고 결측으로 남는다.
    assert row["flow_data_available"] == 0.0
    assert not np.isfinite(row["foreign_flow_20d_to_turnover"])


def test_live_run_records_the_expanded_universe_in_basis(tmp_path, monkeypatch):
    summary = tmp_path / "bde-latest.json"
    summary.write_text(json.dumps(_summary()), encoding="utf-8")
    price = _price_frame()
    rows = _universe_rows(1)
    monkeypatch.setattr(ls, "get_market_series_bundle", lambda **kwargs: ({}, {}))
    monkeypatch.setattr(ls, "get_historical_prices", lambda ticker, market, **kwargs: (price, "test prices"))
    monkeypatch.setattr(ls, "get_company_disclosures",
                        lambda *args, **kwargs: {"records": [], "diagnostics": {"available": False}})
    monkeypatch.setattr(ls, "get_historical_investor_flows",
                        lambda ticker, *, start_date, **kwargs: (_flow_frame(price), "test flows"))
    # 실제 apply_live_universe 경로를 쓰되, 테스트 표본은 1종목이면 충분하다.
    monkeypatch.setattr(ls, "LIVE_UNIVERSE_MIN_SYMBOLS", 1)
    monkeypatch.setattr(ls, "live_universe", lambda: (rows, {"KOSPI": "test universe"}))

    out = tmp_path / "live.json"
    output = ls.run(summary_path=summary, out_path=out)
    assert output["basis"]["universe"]["symbols"]["KOSPI"] == 1
    assert output["cohorts"]["KOSPI"]["symbols"] == 1


def test_live_run_asks_for_disclosures_only_for_signal_candidates(tmp_path, monkeypatch):
    summary = tmp_path / "bde-latest.json"
    summary.write_text(json.dumps(_summary()), encoding="utf-8")
    price = _price_frame()
    rows = _universe_rows(1)
    asked = []
    monkeypatch.setattr(ls, "get_market_series_bundle", lambda **kwargs: ({}, {}))
    monkeypatch.setattr(ls, "get_historical_prices", lambda ticker, market, **kwargs: (price, "test prices"))
    monkeypatch.setattr(ls, "get_historical_investor_flows",
                        lambda ticker, *, start_date, **kwargs: (_flow_frame(price), "test flows"))
    monkeypatch.setattr(ls, "get_company_disclosures",
                        lambda ticker, name, **kwargs: asked.append(ticker) or {
                            "records": [], "diagnostics": {"available": False}})
    monkeypatch.setattr(ls, "LIVE_UNIVERSE_MIN_SYMBOLS", 1)
    monkeypatch.setattr(ls, "live_universe", lambda: (rows, {}))

    # 원신호가 없으면 공시 조회도 없다(200종목 전수 DART 요청 방지).
    monkeypatch.setattr(ls, "qualifying", lambda *args, **kwargs: False)
    output = ls.run(summary_path=summary, out_path=tmp_path / "none.json")
    assert asked == [] and output["disclosure"]["requested"] == 0

    # 원신호가 나온 종목만 공시를 조회한다.
    monkeypatch.setattr(ls, "qualifying", lambda *args, **kwargs: True)
    output = ls.run(summary_path=summary, out_path=tmp_path / "some.json")
    assert sorted(asked) == sorted([rows["KOSPI"][0]["ticker"], rows["KOSDAQ"][0]["ticker"]])
    assert output["disclosure"]["requested"] == 2


def test_live_run_passes_market_flows_instead_of_an_empty_dictionary(tmp_path, monkeypatch):
    summary = tmp_path / "bde-latest.json"
    summary.write_text(json.dumps(_summary()), encoding="utf-8")
    price = _price_frame()
    captured = {}
    real_build = ls.build_market_context

    def spy(frames, macro, cohort, flow_frames=None):
        captured[cohort] = flow_frames
        return real_build(frames, macro, cohort, flow_frames)

    monkeypatch.setattr(ls, "get_market_series_bundle", lambda **kwargs: ({}, {}))
    monkeypatch.setattr(ls, "get_historical_prices",
                        lambda ticker, market, **kwargs: (price, "test prices"))
    monkeypatch.setattr(ls, "get_company_disclosures",
                        lambda *args, **kwargs: {"records": [], "diagnostics": {"available": False}})
    monkeypatch.setattr(ls, "get_historical_investor_flows",
                        lambda ticker, *, start_date, **kwargs: (_flow_frame(price), "test flows"))
    monkeypatch.setattr(ls, "build_market_context", spy)
    monkeypatch.setattr(ls, "apply_live_universe", lambda config, rows=None, source=None: {})

    out = tmp_path / "live.json"
    output = ls.run(summary_path=summary, out_path=out)

    assert set(captured["KOSPI"]) == {"005930"}
    assert output["flow"]["requested"] == 1 and output["flow"]["available"] == 1
    assert output["cohorts"]["KOSPI"]["diagnostics"]["flow_data_available_mean"] == 1.0
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["flow"]["window_days"] == ls.FLOW_WINDOW_DAYS
    assert saved["flow"]["window_end"] == str(pd.Timestamp(price.index[-1]).date())
    assert saved["basis"]["flow_source"].startswith("NAVER")


# --------------------------------------------------------------------------- #
# 나스닥100 연구 판정 블록(🟢 매수(연구))
# --------------------------------------------------------------------------- #
def _us_frames():
    index = pd.date_range("2024-01-01", periods=260, freq="B")
    close = pd.Series(range(260), index=index, dtype=float) + 100.0
    return pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99,
                         "Close": close, "Volume": 1000.0}, index=index)


# --------------------------------------------------------------------------- #
# 5패턴 합산 라이브 확대 (2026-12-05)
# --------------------------------------------------------------------------- #
def _run_with_qualifying(tmp_path, monkeypatch, predicate):
    summary = tmp_path / "bde-latest.json"
    summary.write_text(json.dumps(_summary()), encoding="utf-8")
    price = _price_frame()
    rows = _universe_rows(1)
    monkeypatch.setattr(ls, "get_market_series_bundle", lambda **kwargs: ({}, {}))
    monkeypatch.setattr(ls, "get_historical_prices",
                        lambda ticker, market, **kwargs: (price, "test prices"))
    monkeypatch.setattr(ls, "get_historical_investor_flows",
                        lambda ticker, *, start_date, **kwargs: (_flow_frame(price), "test flows"))
    monkeypatch.setattr(ls, "get_company_disclosures",
                        lambda *args, **kwargs: {"records": [], "diagnostics": {"available": False}})
    monkeypatch.setattr(ls, "LIVE_UNIVERSE_MIN_SYMBOLS", 1)
    monkeypatch.setattr(ls, "live_universe", lambda: (rows, {}))
    monkeypatch.setattr(ls, "qualifying", predicate)
    return ls.run(summary_path=summary, out_path=tmp_path / "live.json")


def test_candidate_uses_five_pattern_union_not_the_legacy_variant(tmp_path, monkeypatch):
    """감사 요약의 legacy_variant(trend_breakout)만 보지 않고 5패턴 중 하나면 후보가 된다."""
    output = _run_with_qualifying(
        tmp_path, monkeypatch,
        lambda row, prev, market, strategy, prior_high: strategy == "momentum_reentry")
    block = output["cohorts"]["KOSPI"]
    assert block["legacy_variant"] == "trend_breakout"          # 요약 값은 기록만 한다
    assert block["pattern_scope"] == "5패턴 합산"
    assert block["patterns"] == list(ls.LIVE_PATTERNS)
    assert len(ls.LIVE_PATTERNS) == 5
    today = block["today_signals"]
    assert [row["ticker"] for row in today] == ["000001"]
    assert today[0]["strategy"] == "momentum_reentry"
    assert today[0]["patterns"] == ["momentum_reentry"]
    assert today[0]["pattern_label"] == "MACD 재상승형"


def test_overlapping_patterns_on_one_day_collapse_to_one_candidate(tmp_path, monkeypatch):
    """같은 종목·같은 날에 패턴이 겹치면 한 건으로 합치고 패턴 이름을 모두 남긴다."""
    wanted = {"trend_breakout", "momentum_reentry"}
    output = _run_with_qualifying(
        tmp_path, monkeypatch,
        lambda row, prev, market, strategy, prior_high: strategy in wanted)
    today = output["cohorts"]["KOSPI"]["today_signals"]
    assert len(today) == 1
    assert today[0]["patterns"] == ["trend_breakout", "momentum_reentry"]
    assert today[0]["strategy"] == "trend_breakout"
    assert today[0]["pattern_label"] == "고점 돌파형 · MACD 재상승형"
    # B+D+E·S+ 판정은 종목·신호일 단위라 패턴이 겹쳐도 한 번만 센다.
    assert output["cohorts"]["KOSPI"]["raw_signal_n"] == 1


def test_live_output_notes_and_basis_name_the_five_pattern_scope(tmp_path, monkeypatch):
    output = _run_with_qualifying(
        tmp_path, monkeypatch,
        lambda row, prev, market, strategy, prior_high: strategy == "trend_pullback")
    basis = output["basis"]["entry_patterns"]
    assert basis["scope"] == "5패턴 합산"
    assert basis["patterns"] == list(ls.LIVE_PATTERNS)
    assert basis["labels"]["trend_pullback"] == "눌림목 반등형"
    assert any("5패턴 합산" in note for note in output["notes"])


def test_us_research_block_counts_states_and_records_missing(monkeypatch):
    import us_research_badge as u
    frames = {"AAPL": _us_frames(), "MSFT": _us_frames()}

    def fake_classify(frame, index_row, code=""):
        return {"state": u.PASSED if code == "AAPL" else u.FAILED,
                "label": "통과" if code == "AAPL" else "미통과", "facts": {"rsi": 51.0}}

    monkeypatch.setattr(u, "classify", fake_classify)

    def boom(*args, **kwargs):
        raise RuntimeError("no price history")

    monkeypatch.setattr(ls, "get_historical_prices", boom)
    block = ls._us_research_block(["AAPL", "MSFT", "NVDA"], frames, {}, {}, {"idx_gap200": 5.0})
    assert block["status"] == "ok"
    assert block["counts"] == {u.PASSED: 1, u.FAILED: 1}
    assert [v["ticker"] for v in block["verdicts"]] == ["AAPL", "MSFT"]
    assert block["missing"][0]["ticker"] == "NVDA"  # limit=None → 시세 조회 시도 후 실패
    assert block["stage"] == u.STAGE and block["exit_spec"] == u.EXIT_SPEC


def test_us_research_block_locks_without_the_index_row(monkeypatch):
    import us_research_badge as u
    block = ls._us_research_block(["AAPL"], {}, {}, {}, {})
    assert block["status"] == "NO_INDEX" and block["verdicts"] == []
    assert "QQQ" in block["note"]


def test_live_run_holds_today_signal_when_close_mismatch_over_two_percent(tmp_path, monkeypatch):
    """종가 교차검증 2% 초과 불일치면 today_signals 단계 판정과 🟢 매수 후보에서 유보한다."""
    import elite_badge
    monkeypatch.setattr(ls, "verify_close",
                        lambda code, market, bar_date, close, source: {
                            "status": "mismatch", "difference_pct": 3.2,
                            "reason": "동일 거래일 종가 불일치 — 매매 판단 이용 금지",
                            "secondary_close": close * 1.03})
    output = _run_with_qualifying(
        tmp_path, monkeypatch,
        lambda row, prev, market, strategy, prior_high: strategy == "trend_breakout")
    block = output["cohorts"]["KOSPI"]
    today = block["today_signals"]
    assert len(today) == 1
    assert today[0]["quote_blocked"] is True
    assert today[0]["quote_check"]["difference_pct"] == 3.2
    assert all(d["accepted"] is False for d in today[0]["stages"].values())
    assert today[0]["stages"]["B+D+E"]["reason"] == ls.QUOTE_HOLD_REASON
    assert block["quote_blocked_n"] == 1
    assert block["s_plus_n"] == 0 and block["s_plus_bde_n"] == 0
    snap = elite_badge.snapshot(
        output, {"cohorts": {"KOSPI": {"instruments": [{"ticker": "000001"}]}}},
        now=str(today[0]["signal_date"]))
    state, reason = elite_badge.verdict(snap, "KR", "000001")
    assert state == elite_badge.NOT_PASSED and "2% 초과" in reason
