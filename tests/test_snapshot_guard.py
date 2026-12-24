"""나쁜 스냅샷 덮어쓰기 방지 가드 회귀 테스트 (네트워크 없음).

지키려는 것:
  1. 2026-12-24 05:12 사례처럼 미국/SOXL 핵심 지표가 비거나 퇴화한 새 스냅샷이
     직전 정상 스냅샷의 SOXL·NASDAQ100 필드를 덮어쓰지 않는다.
  2. 정상 갱신(새 기준일이 더 최신)은 그대로 통과시킨다.
  3. 국내 코호트와 가상투자 계좌는 건드리지 않는다.
"""
import copy
import json

import numpy as np
import pandas as pd

import live_screen as ls
import paper_portfolio
import snapshot_guard as sg


def _soxl(date="2026-12-23", close=40.05):
    return {"cohorts": {"SOXL": {"signal_bar_date": date, "symbols": 1, "rows": [],
                                 "raw_signal_n": 0, "counts_by_stage": {"A": 0}}},
            "price_sources": {"SOXL": {"source": "fdr SOXL", "last": date, "bars": 2761,
                                       "close": close}}}


def _us(date="2026-12-23", verdicts=97, status="ok"):
    rows = [{"ticker": f"T{i:03d}", "state": "PASSED"} for i in range(verdicts)]
    return {"us_research": {"status": status, "index": {"bar_date": date} if date else {},
                            "verdicts": rows, "counts": {"passed": verdicts}}}


def _series(date="2026-12-23", status="cache"):
    return {"market_series": {key: {"status": status, "last_date": date, "source": "fdr"}
                              for key in ("KOSPI", "SP500", "SOX", "QQQ", "VIX")}}


def _healthy(date="2026-12-23", verdicts=97, close=40.05):
    return {"generated_at_kst": "2026-12-24T05:00:00+09:00",
            "paper_portfolio": paper_portfolio.initial(),
            **_soxl(date, close), **_us(date, verdicts), **_series(date)}


def test_healthy_refresh_with_newer_dates_is_kept():
    previous = _healthy("2026-12-23")
    output = _healthy("2026-12-24", verdicts=98, close=41.0)
    output["cohorts"]["KOSPI"] = {"signal_bar_date": "2026-12-24"}
    report = sg.protect(output, previous)
    assert report["triggered"] is False and report["preserved"] == []
    assert output["cohorts"]["SOXL"]["signal_bar_date"] == "2026-12-24"
    assert output["price_sources"]["SOXL"]["close"] == 41.0
    assert output["us_research"]["index"]["bar_date"] == "2026-12-24"
    assert output["snapshot_guard"]["triggered"] is False


def test_bad_snapshot_preserves_healthy_us_and_soxl_fields():
    previous = _healthy("2026-12-23", close=40.05)
    previous["screening_breakdown"] = {
        "total_symbols": 101, "data_unavailable": 0, "valid_symbols": 101,
        "regime_risk_off": 0, "regime_blocked_raw_signal_n": 0, "raw_signal_n": 0,
        "no_signal": 101, "watch_n": 0, "conditions_not_met": 101, "buy_n": 0,
        "data_unavailable_reasons": {}, "watch_breakdown": {}, "watch_reasons_detail": {},
        "by_cohort": {"KOSPI": {"total_symbols": 100, "data_unavailable": 0, "valid_symbols": 100,
                                "regime_risk_off": 0, "regime_blocked_raw_signal_n": 0,
                                "raw_signal_n": 0, "no_signal": 100, "watch_n": 0,
                                "conditions_not_met": 100, "buy_n": 0,
                                "data_unavailable_reasons": {}, "watch_breakdown": {},
                                "watch_reasons_detail": {}},
                      "SOXL": {"total_symbols": 1, "data_unavailable": 0, "valid_symbols": 1,
                               "regime_risk_off": 0, "regime_blocked_raw_signal_n": 0,
                               "raw_signal_n": 0, "no_signal": 1, "watch_n": 0,
                               "conditions_not_met": 1, "buy_n": 0,
                               "data_unavailable_reasons": {}, "watch_breakdown": {},
                               "watch_reasons_detail": {}}}}
    # 05:12 사례: SOXL 종가·기준일 없음, us_research NO_INDEX·판정 0, QQQ 기준일 없음.
    output = {"generated_at_kst": "2026-12-24T05:12:00+09:00", "signal_bar_date": "2026-12-24",
              "paper_portfolio": paper_portfolio.initial(),
              "notes": [],
              "cohorts": {"KOSPI": {"signal_bar_date": "2026-12-24", "today_signals": []},
                          "SOXL": {"status": "NO_PRICE_DATA", "signal_bar_date": None,
                                   "symbols": 1}},
              "price_sources": {"KOSPI": {"last": "2026-12-24"}, "SOXL": {"last": None}},
              "us_research": {"status": "NO_INDEX", "index": {}, "verdicts": []},
              "market_series": {key: {"status": "error", "last_date": None}
                                for key in ("KOSPI", "SP500", "SOX", "QQQ", "VIX")},
              "screening_breakdown": {
                  "total_symbols": 101, "data_unavailable": 1, "valid_symbols": 100,
                  "regime_risk_off": 0, "regime_blocked_raw_signal_n": 0, "raw_signal_n": 0,
                  "no_signal": 100, "watch_n": 0, "conditions_not_met": 100, "buy_n": 0,
                  "data_unavailable_reasons": {"시세 조회 실패": 1}, "watch_breakdown": {},
                  "watch_reasons_detail": {},
                  "by_cohort": {"KOSPI": {"total_symbols": 100, "data_unavailable": 0,
                                          "valid_symbols": 100, "regime_risk_off": 0,
                                          "regime_blocked_raw_signal_n": 0, "raw_signal_n": 0,
                                          "no_signal": 100, "watch_n": 0,
                                          "conditions_not_met": 100, "buy_n": 0,
                                          "data_unavailable_reasons": {}, "watch_breakdown": {},
                                          "watch_reasons_detail": {}},
                                "SOXL": {"total_symbols": 1, "data_unavailable": 1,
                                         "valid_symbols": 0, "regime_risk_off": 0,
                                         "regime_blocked_raw_signal_n": 0, "raw_signal_n": 0,
                                         "no_signal": 0, "watch_n": 0, "conditions_not_met": 0,
                                         "buy_n": 0,
                                         "data_unavailable_reasons": {"시세 조회 실패": 1},
                                         "watch_breakdown": {}, "watch_reasons_detail": {}}}}}
    output["cohorts"]["KOSPI"]["today_signals"] = [{"ticker": "005930"}]

    report = sg.protect(output, previous)

    assert report["triggered"] is True
    assert output["cohorts"]["SOXL"] == previous["cohorts"]["SOXL"]
    assert output["price_sources"]["SOXL"] == previous["price_sources"]["SOXL"]
    assert output["us_research"] == previous["us_research"]
    assert output["market_series"]["QQQ"] == previous["market_series"]["QQQ"]
    assert output["market_series"]["KOSPI"]["last_date"] is None      # 국내는 건드리지 않음
    assert output["cohorts"]["KOSPI"]["today_signals"] == [{"ticker": "005930"}]
    assert output["paper_portfolio"] == previous["paper_portfolio"]
    # SOXL 분해 블록도 보존되고 전체 합계가 다시 맞는다.
    assert output["screening_breakdown"]["by_cohort"]["SOXL"]["data_unavailable"] == 0
    assert output["screening_breakdown"]["data_unavailable"] == 0
    assert output["screening_breakdown"]["conditions_not_met"] == 101
    assert output["screening_breakdown"]["total_symbols"] == 101
    assert "cohorts.SOXL" in report["preserved"] and "us_research" in report["preserved"]
    assert any("SOXL" in d for d in report["details"])
    assert any("NASDAQ100" in d for d in report["details"])
    assert output["snapshot_guard"]["triggered"] is True
    assert any("보존" in note for note in output["notes"])
    assert output["signal_bar_date"] == "2026-12-24"


def test_date_regression_and_verdict_collapse_also_trigger_guard():
    previous = _healthy("2026-12-23", verdicts=97)
    # SOXL 기준일 후퇴
    output = _healthy("2026-12-23", verdicts=97)
    output["cohorts"]["SOXL"]["signal_bar_date"] = "2026-12-22"
    output["price_sources"]["SOXL"]["last"] = "2026-12-22"
    report = sg.protect(output, previous)
    assert report["triggered"] is True
    assert output["cohorts"]["SOXL"]["signal_bar_date"] == "2026-12-23"
    assert "cohorts.SOXL" in report["preserved"]

    # NASDAQ100 판정 수 급감 (97 → 20)
    output = _healthy("2026-12-23", verdicts=97)
    output["us_research"] = _us("2026-12-23", verdicts=20)["us_research"]
    report = sg.protect(output, previous)
    assert report["triggered"] is True
    assert output["us_research"]["verdicts"] == previous["us_research"]["verdicts"]
    assert "us_research" in report["preserved"]

    # 97 → 90 같은 소폭 변동은 정상 갱신으로 통과.
    output = _healthy("2026-12-24", verdicts=90)
    report = sg.protect(output, previous)
    assert report["triggered"] is False
    assert len(output["us_research"]["verdicts"]) == 90


def test_without_previous_healthy_snapshot_nothing_is_changed():
    output = {"generated_at_kst": "x", "cohorts": {"SOXL": {"signal_bar_date": None}},
              "price_sources": {"SOXL": {}}, "us_research": {"status": "NO_INDEX", "verdicts": []}}
    report = sg.protect(output, None)
    assert report["triggered"] is False
    assert output["cohorts"]["SOXL"]["signal_bar_date"] is None
    assert output["us_research"]["status"] == "NO_INDEX"

    unhealthy_previous = {"generated_at_kst": "old",
                          "cohorts": {"SOXL": {"signal_bar_date": None}},
                          "price_sources": {"SOXL": {}},
                          "us_research": {"status": "NO_INDEX", "verdicts": []}}
    output2 = copy.deepcopy(output)
    report = sg.protect(output2, unhealthy_previous)
    assert report["triggered"] is False
    assert output2["us_research"]["status"] == "NO_INDEX"


def test_live_run_preserves_previous_us_fields_before_writing(tmp_path, monkeypatch):
    """live_screen.run()이 직전 발행본을 읽어 가드한 결과를 파일에 쓴다."""
    dates = pd.bdate_range(end="2026-12-01", periods=300)
    rng = np.random.default_rng(3)
    close = np.maximum(10000 + np.cumsum(rng.normal(0, 60, 300)), 1000.0)
    price = pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99,
                          "Close": close,
                          "Volume": rng.integers(100000, 500000, 300).astype(float)},
                         index=dates)
    flows = pd.DataFrame({"foreign_net_shares": np.linspace(-1000, 4000, 40),
                          "institution_net_shares": np.linspace(2000, -500, 40)},
                         index=dates[-40:])
    summary = {"schema_version": 1, "generated_utc": "2026-11-26T07:41:35+00:00",
               "source": {"report_created_utc": "2026-11-25T14:35:29+00:00",
                          "sample_start": "2016-01-01"},
               "stage_order": ["A", "B", "B+D", "C", "D", "B+D+E"],
               "stage_labels": {"A": "legacy_only", "B": "legacy_risk_off_hard_gate",
                                "B+D": "legacy_risk_off_disclosure",
                                "C": "legacy_risk_off_trend_filter",
                                "D": "legacy_risk_off_trend_disclosure",
                                "B+D+E": "legacy_risk_off_disclosure_earnings"},
               "cohorts": {"KOSPI": {"selected_policy": {"label": "B+D+E"},
                                     "legacy_variant": "trend_breakout",
                                     "stage_params": {"A": {"stage": "legacy_only", "params": {}},
                                                      "B": {"stage": "legacy_risk_off_hard_gate",
                                                            "params": {}},
                                                      "B+D+E": {"stage": "legacy_risk_off_disclosure_earnings",
                                                                "params": {"disclosure_bad_60d_max": 0,
                                                                           "disclosure_periodic_days_since_floor": 20,
                                                                           "opm_min": 0}}},
                                     "instruments": [{"ticker": "005930", "name": "삼성전자"}]},
                        "KOSDAQ": {"selected_policy": {"label": "D"},
                                    "legacy_variant": "trend_breakout",
                                    "stage_params": {"A": {"stage": "legacy_only", "params": {}}},
                                    "instruments": [{"ticker": "196170", "name": "알테오젠"}]}}}
    summary_path = tmp_path / "bde-latest.json"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    out = tmp_path / "live.json"
    previous = _healthy("2026-12-23")
    out.write_text(json.dumps(previous), encoding="utf-8")

    monkeypatch.setattr(ls, "get_market_series_bundle", lambda **kwargs: ({}, {}))
    monkeypatch.setattr(ls, "get_historical_prices", lambda ticker, market, **kwargs: (price, "test"))
    monkeypatch.setattr(ls, "get_historical_investor_flows",
                        lambda ticker, *, start_date, **kwargs: (flows, "test"))
    monkeypatch.setattr(ls, "get_company_disclosures",
                        lambda *args, **kwargs: {"records": [], "diagnostics": {"available": False}})
    monkeypatch.setattr(ls, "LIVE_UNIVERSE_MIN_SYMBOLS", 1)
    monkeypatch.setattr(ls, "live_universe", lambda: (
        {"KOSPI": [{"ticker": "005930", "name": "삼성전자"}],
         "KOSDAQ": [{"ticker": "196170", "name": "알테오젠"}]}, {}))
    monkeypatch.setattr(ls, "qualifying", lambda *args, **kwargs: False)

    output = ls.run(summary_path=summary_path, out_path=out)
    assert output["snapshot_guard"]["triggered"] is True
    assert output["cohorts"]["SOXL"]["signal_bar_date"] == "2026-12-23"
    assert output["us_research"]["status"] == "ok"
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["snapshot_guard"]["triggered"] is True
    assert saved["cohorts"]["SOXL"]["signal_bar_date"] == "2026-12-23"
    assert saved["price_sources"]["SOXL"]["close"] == 40.05
