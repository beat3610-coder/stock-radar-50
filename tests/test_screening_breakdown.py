"""매수 0건 이유 분해(Screening Breakdown) 회귀 테스트 (네트워크 없음).

지키려는 것:
  1. 전체 = ① 데이터/시세 미확인 + ② RISK_OFF 보류 + ③ 진입·매수 조건 미달(그중 🟡 관심) + ④ 🟢 매수
     로 겹치지 않게 나뉘고 합이 전체 스캔 종목 수와 같다.
  2. RISK_OFF면 시세 확인 종목 전부가 ②로 잡히고, 원신호가 있어도 🟢 매수·🟡 관심으로 세지 않는다.
  3. live_screen.run()이 분해 블록을 후보 파일에 저장하고, 옛 파일(분해 필드 없음)은 화면에서 안전히 폴백한다.
"""
import json
import os

import numpy as np
import pandas as pd
import pytest

import live_panels
import live_screen as ls


def _row(ticker, accepted=True, reason=None, s_plus=True, failed=(), with_elite=True):
    row = {"ticker": ticker, "name": f"종목{ticker}", "strategy": "trend_breakout",
           "signal_date": "2026-12-18", "close": 1000.0, "stop": 900.0, "take": 1200.0,
           "stages": {"B+D+E": {"accepted": accepted, "reason": reason}}}
    if with_elite:
        flags = {key: key not in failed for key in ("near_high", "volume_strong", "inst_buy", "rsi_band")}
        row["elite"] = {**flags, "s_plus": bool(s_plus) and not failed, "missing": []}
    return row


def test_breakdown_splits_total_into_disjoint_steps():
    rows = [_row("000001"),                                                   # 🟢 매수
            _row("000002", accepted=False, reason="PERIODIC_REPORT_TOO_RECENT"),  # 🟡 관심 B+D+E
            _row("000003", s_plus=False, failed=("volume_strong",))]          # 🟡 관심 S+
    b = ls._cohort_breakdown("KOSPI", total_symbols=10,
                             data_issues={"000004": "price_error", "000005": "insufficient_bars"},
                             today=rows, bar_date="2026-12-18", market_regime="NEUTRAL")
    assert b["total_symbols"] == 10
    assert b["data_unavailable"] == 2
    assert b["data_unavailable_reasons"] == {"시세 조회 실패": 1,
                                             "가격 이력 부족(연구 최소 봉 미달)": 1}
    assert b["valid_symbols"] == 8
    assert b["regime_risk_off"] == 0
    assert b["raw_signal_n"] == 3
    assert b["buy_n"] == 1
    assert b["watch_n"] == 2
    assert b["no_signal"] == 5
    assert b["conditions_not_met"] == 7
    assert b["watch_breakdown"] == {ls.WATCH_REASON_BDE: 1, ls.WATCH_REASON_S_PLUS: 1,
                                    ls.WATCH_REASON_S_PLUS_MISSING: 0}
    assert (b["data_unavailable"] + b["regime_risk_off"] + b["conditions_not_met"]
            + b["buy_n"]) == b["total_symbols"]


def test_watch_without_elite_payload_is_bucketed_as_missing_s_plus():
    b = ls._cohort_breakdown("KOSPI", total_symbols=1, data_issues={},
                             today=[_row("000001", with_elite=False)],
                             bar_date="2026-12-18", market_regime="NEUTRAL")
    assert b["watch_n"] == 1 and b["watch_breakdown"][ls.WATCH_REASON_S_PLUS_MISSING] == 1
    assert b["buy_n"] == 0 and b["conditions_not_met"] == 1


def test_risk_off_blocks_every_valid_symbol_and_keeps_raw_signal_count():
    b = ls._cohort_breakdown("KOSDAQ", total_symbols=6,
                             data_issues={"000005": "stale_bar"},
                             today=[_row("000001")], bar_date="2026-12-18",
                             market_regime="RISK_OFF")
    assert b["valid_symbols"] == 5
    assert b["regime_risk_off"] == 5
    assert b["regime_blocked_raw_signal_n"] == 1
    assert b["raw_signal_n"] == 0 and b["buy_n"] == 0 and b["watch_n"] == 0
    assert b["no_signal"] == 0 and b["conditions_not_met"] == 0
    assert b["data_unavailable"] + b["regime_risk_off"] + b["buy_n"] == b["total_symbols"]


def test_screening_breakdown_sums_cohorts_and_includes_no_price_cohorts():
    cohorts = {
        "KOSPI": {"rows": [_row("000001")], "today_signals": [_row("000001")],
                  "signal_bar_date": "2026-12-18", "symbols": 10, "total_symbols": 10,
                  "data_issues": {"000010": "price_error"},
                  "diagnostics": {"market_regime": "NEUTRAL"}},
        "KOSDAQ": {"rows": [], "today_signals": [], "signal_bar_date": "2026-12-18",
                   "symbols": 2, "total_symbols": 2, "data_issues": {},
                   "diagnostics": {"market_regime": "RISK_OFF"}},
        "SOXL": {"status": "NO_PRICE_DATA", "symbols": 0, "total_symbols": 1,
                 "data_issues": {"SOXL": "price_error"}},
    }
    overall = ls._screening_breakdown(cohorts, "2026-12-18", "2026-12-18T20:00:00+09:00")
    assert overall["bar_date"] == "2026-12-18"
    assert overall["total_symbols"] == 13
    assert overall["data_unavailable"] == 2
    assert overall["regime_risk_off"] == 2
    assert overall["buy_n"] == 1
    assert overall["watch_n"] == 0
    assert overall["conditions_not_met"] == 8
    assert (overall["data_unavailable"] + overall["regime_risk_off"]
            + overall["conditions_not_met"] + overall["buy_n"]) == overall["total_symbols"]
    assert set(overall["by_cohort"]) == {"KOSPI", "KOSDAQ", "SOXL"}
    assert overall["by_cohort"]["SOXL"]["data_unavailable"] == 1
    assert overall["data_unavailable_reasons"]["시세 조회 실패"] == 2


# --------------------------------------------------------------------------- #
# live_screen.run() 통합: 분해 블록이 저장되고 합이 전체와 같다
# --------------------------------------------------------------------------- #
def _summary():
    return {
        "schema_version": 1, "generated_utc": "2026-11-26T07:41:35+00:00",
        "source": {"report_created_utc": "2026-11-25T14:35:29+00:00", "sample_start": "2016-01-01"},
        "stage_order": ["A", "B", "B+D", "C", "D", "B+D+E"],
        "stage_labels": {"A": "legacy_only", "B": "legacy_risk_off_hard_gate",
                         "B+D": "legacy_risk_off_disclosure", "C": "legacy_risk_off_trend_filter",
                         "D": "legacy_risk_off_trend_disclosure",
                         "B+D+E": "legacy_risk_off_disclosure_earnings"},
        "cohorts": {
            "KOSPI": {"selected_policy": {"label": "B+D+E"}, "legacy_variant": "trend_breakout",
                      "stage_params": {"A": {"stage": "legacy_only", "params": {}},
                                       "B": {"stage": "legacy_risk_off_hard_gate", "params": {}},
                                       "B+D+E": {"stage": "legacy_risk_off_disclosure_earnings",
                                                 "params": {"disclosure_bad_60d_max": 0,
                                                            "disclosure_periodic_days_since_floor": 20,
                                                            "opm_min": 0}}},
                      "instruments": [{"ticker": "005930", "name": "삼성전자"}]},
            "KOSDAQ": {"selected_policy": {"label": "D"}, "legacy_variant": "trend_breakout",
                       "stage_params": {"A": {"stage": "legacy_only", "params": {}}},
                       "instruments": [{"ticker": "196170", "name": "알테오젠"}]},
        },
    }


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


def test_live_run_saves_breakdown_and_counts_price_failure(tmp_path, monkeypatch):
    summary = tmp_path / "bde-latest.json"
    summary.write_text(json.dumps(_summary()), encoding="utf-8")
    price = _price_frame()
    rows = {"KOSPI": [{"ticker": "000001", "name": "종목1"}, {"ticker": "000002", "name": "종목2"}],
            "KOSDAQ": [{"ticker": "000003", "name": "종목3"}]}

    def fake_prices(ticker, market, **kwargs):
        if ticker == "000002":
            raise RuntimeError("price source down")
        return price, "test prices"

    monkeypatch.setattr(ls, "get_market_series_bundle", lambda **kwargs: ({}, {}))
    monkeypatch.setattr(ls, "get_historical_prices", fake_prices)
    monkeypatch.setattr(ls, "get_historical_investor_flows",
                        lambda ticker, *, start_date, **kwargs: (_flow_frame(price), "test flows"))
    monkeypatch.setattr(ls, "get_company_disclosures",
                        lambda *args, **kwargs: {"records": [], "diagnostics": {"available": False}})
    monkeypatch.setattr(ls, "LIVE_UNIVERSE_MIN_SYMBOLS", 1)
    monkeypatch.setattr(ls, "live_universe", lambda: (rows, {}))
    monkeypatch.setattr(ls, "qualifying", lambda row, prev, market, strategy, prior_high: True)

    out = tmp_path / "live.json"
    output = ls.run(summary_path=summary, out_path=out)
    breakdown = output["screening_breakdown"]
    assert breakdown["total_symbols"] == 3
    assert breakdown["data_unavailable"] == 1
    assert breakdown["by_cohort"]["KOSPI"]["data_unavailable_reasons"] == {"시세 조회 실패": 1}
    assert breakdown["by_cohort"]["KOSPI"]["raw_signal_n"] == 1
    assert breakdown["by_cohort"]["KOSDAQ"]["raw_signal_n"] == 1
    assert breakdown["buy_n"] == sum(block.get("s_plus_bde_n", 0)
                                     for block in output["cohorts"].values())
    assert (breakdown["data_unavailable"] + breakdown["regime_risk_off"]
            + breakdown["conditions_not_met"] + breakdown["buy_n"]) == breakdown["total_symbols"]
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["screening_breakdown"]["total_symbols"] == 3


def test_risk_off_run_puts_all_valid_symbols_in_regime_bucket(tmp_path, monkeypatch):
    summary = tmp_path / "bde-latest.json"
    summary.write_text(json.dumps(_summary()), encoding="utf-8")
    price = _price_frame()
    rows = {"KOSPI": [{"ticker": "000001", "name": "종목1"}],
            "KOSDAQ": [{"ticker": "000003", "name": "종목3"}]}
    real_build = ls.build_market_context

    def risk_off_context(cframes, macro, cohort, flow_frames=None):
        context = real_build(cframes, macro, cohort, flow_frames)
        last_day = str(pd.Timestamp(price.index[-1]).date())
        context["regime_by_date"] = {last_day: "RISK_OFF"}
        for ticker_days in (context.get("features") or {}).values():
            for day_row in ticker_days.values():
                day_row["market_regime"] = "RISK_OFF"
        return context

    monkeypatch.setattr(ls, "get_market_series_bundle", lambda **kwargs: ({}, {}))
    monkeypatch.setattr(ls, "get_historical_prices", lambda ticker, market, **kwargs: (price, "test"))
    monkeypatch.setattr(ls, "get_historical_investor_flows",
                        lambda ticker, *, start_date, **kwargs: (_flow_frame(price), "test"))
    monkeypatch.setattr(ls, "get_company_disclosures",
                        lambda *args, **kwargs: {"records": [], "diagnostics": {"available": False}})
    monkeypatch.setattr(ls, "LIVE_UNIVERSE_MIN_SYMBOLS", 1)
    monkeypatch.setattr(ls, "live_universe", lambda: (rows, {}))
    monkeypatch.setattr(ls, "qualifying", lambda *args, **kwargs: True)
    monkeypatch.setattr(ls, "build_market_context", risk_off_context)

    output = ls.run(summary_path=summary, out_path=tmp_path / "live.json")
    breakdown = output["screening_breakdown"]
    assert breakdown["total_symbols"] == 2
    assert breakdown["regime_risk_off"] == 2
    assert breakdown["regime_blocked_raw_signal_n"] == 2
    assert breakdown["raw_signal_n"] == 0
    assert breakdown["buy_n"] == 0 and breakdown["watch_n"] == 0
    assert breakdown["conditions_not_met"] == 0
    for cohort in ("KOSPI", "KOSDAQ"):
        assert breakdown["by_cohort"][cohort]["regime_risk_off"] == 1


# --------------------------------------------------------------------------- #
# UI 폴백: 구형 JSON(분해 필드 없음)도 깨지지 않는다
# --------------------------------------------------------------------------- #
def test_breakdown_of_returns_none_for_old_or_missing_payload():
    assert live_panels.breakdown_of(None) is None
    assert live_panels.breakdown_of({"signal_bar_date": "2026-12-18", "cohorts": {}}) is None
    assert live_panels.breakdown_of({"screening_breakdown": {"wrong": 1}}) is None


def test_breakdown_card_and_table_show_stored_numbers():
    block = {"bar_date": "2026-12-18", "total_symbols": 203, "data_unavailable": 3,
             "regime_risk_off": 1, "conditions_not_met": 199, "watch_n": 0, "buy_n": 0,
             "data_unavailable_reasons": {"시세 조회 실패": 3},
             "watch_breakdown": {}, "regime_blocked_raw_signal_n": 0,
             "by_cohort": {"KOSPI": {"bar_date": "2026-12-18", "market_regime": "NEUTRAL",
                                     "total_symbols": 100, "data_unavailable": 3,
                                     "regime_risk_off": 0, "conditions_not_met": 97,
                                     "watch_n": 0, "buy_n": 0}}}
    html = live_panels.breakdown_card_html(block)
    assert "기준일 🟢 매수 0건 — 이유 분해" in html
    assert "① 데이터·시세 미확인</b> 3" in html
    assert "② RISK_OFF 보류</b> 1" in html
    assert "③ 진입·매수 조건 미달</b> 199" in html and "그중 🟡 관심 0" in html
    assert "④ 최종 🟢 매수</b> 0" in html
    frame = live_panels.breakdown_table(block)
    assert list(frame.columns)[0] == "시장" and frame.iloc[0]["시장"] == "코스피"
    assert frame.iloc[0]["전체"] == 100 and frame.iloc[0]["④ 🟢 매수"] == 0


def test_breakdown_panel_renders_old_file_fallback_without_error(tmp_path):
    from streamlit.testing.v1 import AppTest
    repo = os.getcwd()
    script = tmp_path / "breakdown_app.py"
    script.write_text(
        "import sys\n"
        f"sys.path.insert(0, {repo!r})\n"
        "import streamlit as st\n"
        "import live_panels\n"
        "live_panels.render_screening_breakdown(st, {'signal_bar_date': '2026-12-18', 'cohorts': {}})\n",
        encoding="utf-8")
    at = AppTest.from_file(str(script), default_timeout=30).run()
    assert not at.exception, [str(x.message) for x in at.exception]
    assert any("구형 형식" in str(x.value) for x in at.caption)
