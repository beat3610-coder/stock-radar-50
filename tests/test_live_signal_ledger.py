"""실전 신호 자동 기록부(Live Signal Ledger) 회귀 테스트 (네트워크 없음).

지키려는 것:
  1. 🟢 매수는 B+D+E 통과 + S+ 4조건일 때만이고, 나머지 원신호는 🟡 관심으로 기록된다.
  2. 같은 종목·같은 날 신호는 여러 번 갱신해도 한 번만 기록된다(중복 없음).
  3. 다음 거래일 시초가를 진입 기준가로, 5·10거래일 종가 기준 방향 적중과 실제 매수 수익률을
     분리해서 기록하고 코스피 등락률과 비교한다.
  4. 목표/손절 도달은 일봉 고가·저가 기준이며 같은 날 양쪽이면 손절을 먼저 친다.
  5. 실전 신호가 없으면 가짜 기록 없이 빈 목록과 정직한 안내문을 남긴다.
"""
import json
import os

import numpy as np
import pandas as pd
import pytest

import live_panels
import live_screen as ls
import live_signal_ledger as L


def _row(ticker="000001", name="테스트종목", buy=True, close=100.0, stop=90.0, take=120.0,
         date="2026-12-18", reason=None):
    row = {"ticker": ticker, "name": name, "strategy": "trend_breakout",
           "patterns": ["trend_breakout", "momentum_reentry"],
           "pattern_label": "고점 돌파형 · MACD 재상승형",
           "signal_date": date, "close": close, "stop": stop, "take": take,
           "risk_pct": round(100 * (close - stop) / close, 2), "rr_planned": 1.7,
           "market_regime": "NEUTRAL",
           "stages": {"B+D+E": {"accepted": bool(buy), "reason": reason}}}
    if buy:
        row["elite"] = {"near_high": True, "volume_strong": True, "inst_buy": True,
                        "rsi_band": True, "s_plus": True, "missing": []}
    else:
        row["elite"] = {"near_high": True, "volume_strong": False, "inst_buy": True,
                        "rsi_band": True, "s_plus": False, "missing": []}
    return row


def _output(rows_by_cohort, bar="2026-12-18"):
    cohorts = {}
    for cohort, rows in rows_by_cohort.items():
        cohorts[cohort] = {"signal_bar_date": bar, "today_signals": list(rows)}
    return {"signal_bar_date": bar, "cohorts": cohorts}


def _frame(closes, opens=None, highs=None, lows=None, start="2026-12-01"):
    dates = pd.bdate_range(start=start, periods=len(closes))
    closes = np.asarray(closes, dtype=float)
    opens = closes.copy() if opens is None else np.asarray(opens, dtype=float)
    highs = closes * 1.0 if highs is None else np.asarray(highs, dtype=float)
    lows = closes * 1.0 if lows is None else np.asarray(lows, dtype=float)
    return pd.DataFrame({"Open": opens, "High": highs, "Low": lows, "Close": closes,
                         "Volume": np.full(len(closes), 1000.0)}, index=dates)


def _kospi(closes, start="2026-12-01"):
    dates = pd.bdate_range(start=start, periods=len(closes))
    return pd.DataFrame({"Close": np.asarray(closes, dtype=float)}, index=dates)


def test_grade_of_requires_bde_pass_and_s_plus():
    assert L.grade_of(_row(buy=True)) == L.GRADE_BUY
    assert L.grade_of(_row(buy=False, reason="PERIODIC_REPORT_TOO_RECENT")) == L.GRADE_WATCH
    no_elite = _row(buy=True)
    no_elite.pop("elite")
    assert L.grade_of(no_elite) == L.GRADE_WATCH and "S+ 판정 자료 없음" in L.grade_reason(no_elite)
    weak = _row(buy=True)
    weak["elite"]["volume_strong"] = False
    weak["elite"]["s_plus"] = False
    assert L.grade_of(weak) == L.GRADE_WATCH and "거래량 20일평균 2.0배" in L.grade_reason(weak)


def test_new_signals_are_recorded_once_and_wait_for_next_open(tmp_path):
    path = tmp_path / "ledger.json"
    frame = _frame([100.0] * 3, start="2026-12-16")  # 신호일이 마지막 봉 → 다음 거래일 없음
    signal_day = str(frame.index[-1].date())
    rows = [_row("000001", buy=True, date=signal_day), _row("000002", buy=False, date=signal_day)]
    output = _output({"KOSPI": rows}, bar=signal_day)
    frames = {"000001": frame, "000002": frame.copy()}

    ledger = L.update_ledger(output, frames=frames, ledger_path=path, now="2026-12-18 20:00")
    assert len(ledger["signals"]) == 2
    assert {r["id"] for r in ledger["signals"]} == {f"KOSPI:000001:{signal_day}",
                                                     f"KOSPI:000002:{signal_day}"}
    by_grade = {r["ticker"]: r for r in ledger["signals"]}
    assert by_grade["000001"]["grade"] == L.GRADE_BUY
    assert by_grade["000002"]["grade"] == L.GRADE_WATCH
    for record in ledger["signals"]:
        assert record["tracking_status"] == "WAITING_ENTRY"
        assert record["entry_open"] is None and record["outcomes"] == {"5d": None, "10d": None}
        assert record["signal_close"] == 100.0 and record["stop"] == 90.0 and record["take"] == 120.0
    assert ledger["summary"]["buy_n"] == 1 and ledger["summary"]["watch_n"] == 1

    # 같은 결과로 다시 갱신해도 중복 기록이 생기지 않는다.
    again = L.update_ledger(output, frames=frames, ledger_path=path, now="2026-12-18 21:00")
    assert len(again["signals"]) == 2 and again["last_run_new_signal_ids"] == []
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert len(saved["signals"]) == 2


def test_ledger_tracks_entry_open_horizons_and_kospi(tmp_path):
    path = tmp_path / "ledger.json"
    closes = [100, 103, 105, 108, 107, 110, 111, 112, 113, 114, 115, 116]
    opens = [100, 102, 104, 106, 107, 108, 110, 111, 112, 113, 114, 115]
    highs = [c * 1.01 for c in closes]
    lows = [c * 0.99 for c in closes]
    frame = _frame(closes, opens=opens, highs=highs, lows=lows)
    signal_day = str(frame.index[0].date())
    output = _output({"KOSPI": [_row("000001", buy=True, date=signal_day)]}, bar=signal_day)
    kospi = _kospi([1000, 1002, 1004, 1006, 1008, 1010, 1020, 1030, 1040, 1045, 1050, 1055])

    # 1거래일 뒤: 진입 기준가 = 다음 거래일 시초가(102), 시초 갭 +2.0%.
    partial = L.update_ledger(output, frames={"000001": frame.iloc[:2]},
                              ledger_path=path, now="2026-12-19 20:00")
    record = partial["signals"][0]
    assert record["tracking_status"] == "TRACKING"
    assert record["entry_date"] == str(frame.index[1].date()) and record["entry_open"] == 102.0
    assert record["entry_gap_pct"] == 2.0
    assert record["outcomes"] == {"5d": None, "10d": None}
    assert record["trading_days_tracked"] == 1

    # 5거래일 경과: 5일 결과만 채워진다.
    five = L.update_ledger(output, frames={"000001": frame.iloc[:6]},
                           ledger_path=path, now="2026-12-26 20:00",
                           kospi_frame=kospi.iloc[:6])
    record = five["signals"][0]
    o5 = record["outcomes"]["5d"]
    assert record["outcomes"]["10d"] is None
    assert o5["as_of_date"] == str(frame.index[5].date()) and o5["close"] == 110.0
    assert o5["direction_return_pct"] == 10.0 and o5["direction_hit"] is True
    assert o5["entry_return_pct"] == pytest.approx(100 * (110 / 102 - 1), abs=0.01)
    assert o5["entry_net_return_pct"] == pytest.approx(o5["entry_return_pct"] - 0.35, abs=0.01)
    assert o5["kospi_return_pct"] == 1.0
    assert o5["excess_vs_kospi_pct"] == 9.0
    assert o5["entry_excess_vs_kospi_pct"] == pytest.approx(o5["entry_return_pct"] - 1.0, abs=0.01)
    assert o5["target_hit"] is False and o5["stop_hit"] is False
    assert record["trading_days_tracked"] == 5 and record["tracking_status"] == "TRACKING"

    # 10거래일 경과: 10일 결과와 종료 상태, 방향 적중과 실제 매수 수익률 분리 집계.
    full = L.update_ledger(output, frames={"000001": frame},
                           ledger_path=path, now="2027-01-05 20:00", kospi_frame=kospi)
    record = full["signals"][0]
    o10 = record["outcomes"]["10d"]
    assert record["tracking_status"] == "CLOSED_TIME" and record["trading_days_tracked"] == 10
    assert o10["direction_return_pct"] == 15.0 and o10["direction_hit"] is True
    assert o10["entry_return_pct"] == pytest.approx(100 * (115 / 102 - 1), abs=0.01)
    assert o10["kospi_return_pct"] == 5.0
    assert o10["excess_vs_kospi_pct"] == 10.0
    assert o10["target_hit"] is False and o10["stop_hit"] is False
    summary = full["summary"]["by_grade"][L.GRADE_BUY]
    assert summary["direction_5d"]["hit_rate_pct"] == 100.0
    assert summary["direction_10d"]["hit_rate_pct"] == 100.0
    assert summary["entry_10d"]["avg_return_pct"] == pytest.approx(o10["entry_return_pct"], abs=0.01)
    assert summary["entry_10d"]["win_rate_pct"] == 100.0
    assert full["summary"]["watch_n"] == 0


def test_same_day_target_and_stop_counts_stop_first(tmp_path):
    path = tmp_path / "ledger.json"
    closes = [100, 101, 100] + [100] * 9
    opens = [100, 101, 101] + [100] * 9
    highs = [100, 105, 112] + [101] * 9   # 셋째 날 고가 112 >= 목표 110
    lows = [100, 99, 94] + [99] * 9       # 같은 날 저가 94 <= 손절 95
    frame = _frame(closes, opens=opens, highs=highs, lows=lows)
    signal_day = str(frame.index[0].date())
    output = _output({"KOSPI": [_row("000001", buy=True, stop=95.0, take=110.0, date=signal_day)]},
                     bar=signal_day)
    ledger = L.update_ledger(output, frames={"000001": frame}, ledger_path=path,
                             now="2027-01-01 20:00")
    record = ledger["signals"][0]
    assert record["first_event"] == "stop" and record["tracking_status"] == "CLOSED_STOP"
    assert record["first_event_date"] == str(frame.index[2].date())
    assert record["first_event_day"] == 2
    o5 = record["outcomes"]["5d"]
    assert o5["stop_hit"] is True and o5["target_hit"] is False
    assert o5["first_event"] == "stop"


def test_gap_above_target_closes_at_open(tmp_path):
    path = tmp_path / "ledger.json"
    frame = _frame([100, 111, 110] + [110] * 9, opens=[100, 115, 110] + [110] * 9,
                   highs=[100, 116, 111] + [111] * 9, lows=[100, 109, 109] + [109] * 9)
    signal_day = str(frame.index[0].date())
    output = _output({"KOSPI": [_row("000001", buy=True, stop=90.0, take=110.0, date=signal_day)]},
                     bar=signal_day)
    ledger = L.update_ledger(output, frames={"000001": frame}, ledger_path=path,
                             now="2027-01-01 20:00")
    record = ledger["signals"][0]
    assert record["entry_open"] == 115.0 and record["entry_gap_pct"] == 15.0
    assert record["first_event"] == "take_gap" and record["tracking_status"] == "CLOSED_TARGET"
    assert record["outcomes"]["5d"]["target_hit"] is True
    assert record["outcomes"]["5d"]["entry_return_pct"] == pytest.approx(100 * (110 / 115 - 1), abs=0.01)


def test_kospi_close_falls_back_to_prior_session_for_us_dates():
    kospi = _kospi([1000, 1010], start="2026-12-17")  # 12-17, 12-18만 있는 코스피
    series = L._kospi_close_series(kospi)
    # 미국 종목 봉 날짜(12-19)에 코스피 봉이 없으면 직전 거래일(12-18) 종가를 쓴다.
    assert L._close_on_or_before(series, "2026-12-19") == 1010.0
    assert L._close_on_or_before(series, "2026-12-17") == 1000.0
    assert L._close_on_or_before(series, "2026-12-16") is None


def test_empty_ledger_is_honest_and_summary_of_empty_has_zero_buy():
    ledger = L.empty_ledger(now="2026-12-20 18:00")
    assert ledger["signals"] == []
    summary = ledger["summary"]
    assert summary["buy_n"] == 0 and summary["watch_n"] == 0 and summary["total_n"] == 0
    assert summary["empty_buy_message"] == L.EMPTY_BUY_MESSAGE
    assert L.EMPTY_BUY_MESSAGE == "아직 누적된 실전 🟢 매수 신호 0건 — 다음 신호 발생 시 자동 기록·추적됩니다"
    assert ledger["hold_days"] == 10 and ledger["horizons"] == [5, 10]


def test_update_with_no_today_signals_keeps_ledger_empty(tmp_path):
    path = tmp_path / "ledger.json"
    output = {"signal_bar_date": "2026-12-18",
              "cohorts": {"KOSPI": {"signal_bar_date": "2026-12-18", "today_signals": []},
                          "KOSDAQ": {"signal_bar_date": "2026-12-18", "today_signals": []}}}
    ledger = L.update_ledger(output, frames={}, ledger_path=path, now="2026-12-18 20:00")
    assert ledger["signals"] == []
    assert ledger["summary"]["buy_n"] == 0
    assert ledger["summary"]["empty_buy_message"] == L.EMPTY_BUY_MESSAGE
    assert json.loads(path.read_text(encoding="utf-8"))["signals"] == []


def test_default_ledger_path_only_uses_repo_data_for_default_output(tmp_path):
    assert ls.default_ledger_path(ls.OUT_PATH) == ls.LEDGER_PATH
    assert ls.default_ledger_path(tmp_path / "live.json") == tmp_path / "live-signal-ledger.json"


def test_ledger_constants_match_audit_baseline():
    """기록부의 보유기간·비용 가정은 감사 기준(audit_300)을 바꾸지 않고 그대로 따른다."""
    import audit_300
    assert L.HOLD_DAYS == audit_300.HOLD_DAYS == 10
    assert L.COST_PCT == audit_300.COST_PCT


def test_live_run_writes_signal_ledger_next_to_output(tmp_path, monkeypatch):
    summary = {
        "schema_version": 1,
        "source": {"report_created_utc": "2026-11-25T14:35:29+00:00", "sample_start": "2016-01-01"},
        "stage_order": ["A", "B", "B+D", "C", "D", "B+D+E"],
        "stage_labels": {"A": "legacy_only", "B": "legacy_risk_off_hard_gate",
                         "B+D": "legacy_risk_off_disclosure", "C": "legacy_risk_off_trend_filter",
                         "D": "legacy_risk_off_trend_disclosure",
                         "B+D+E": "legacy_risk_off_disclosure_earnings"},
        "cohorts": {"KOSPI": {"selected_policy": {"label": "B+D+E"}, "legacy_variant": "trend_breakout",
                              "stage_params": {"A": {"stage": "legacy_only", "params": {}},
                                               "B": {"stage": "legacy_risk_off_hard_gate", "params": {}},
                                               "B+D+E": {"stage": "legacy_risk_off_disclosure_earnings",
                                                         "params": {"disclosure_bad_60d_max": 0,
                                                                    "disclosure_periodic_days_since_floor": 20,
                                                                    "opm_min": 0}}},
                              "instruments": [{"ticker": "005930", "name": "삼성전자"}]},
                    "KOSDAQ": {"selected_policy": {"label": "D"}, "legacy_variant": "trend_breakout",
                               "stage_params": {"A": {"stage": "legacy_only", "params": {}}},
                               "instruments": [{"ticker": "196170", "name": "알테오젠"}]}}}
    summary_path = tmp_path / "bde-latest.json"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    rng = np.random.default_rng(5)
    dates = pd.bdate_range(end="2026-12-18", periods=300)
    close = np.maximum(10000 + np.cumsum(rng.normal(0, 60, 300)), 1000.0)
    price = pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99,
                          "Close": close, "Volume": rng.integers(100000, 500000, 300).astype(float)},
                         index=dates)
    flows = pd.DataFrame({"foreign_net_shares": np.linspace(-1000, 4000, 40),
                          "institution_net_shares": np.linspace(2000, -500, 40)}, index=dates[-40:])
    rows = {"KOSPI": [{"ticker": "000001", "name": "종목1"}],
            "KOSDAQ": [{"ticker": "000003", "name": "종목3"}]}
    monkeypatch.setattr(ls, "get_market_series_bundle", lambda **kwargs: ({}, {}))
    monkeypatch.setattr(ls, "get_historical_prices", lambda ticker, market, **kwargs: (price, "test"))
    monkeypatch.setattr(ls, "get_historical_investor_flows",
                        lambda ticker, *, start_date, **kwargs: (flows, "test"))
    monkeypatch.setattr(ls, "get_company_disclosures",
                        lambda *args, **kwargs: {"records": [], "diagnostics": {"available": False}})
    monkeypatch.setattr(ls, "LIVE_UNIVERSE_MIN_SYMBOLS", 1)
    monkeypatch.setattr(ls, "live_universe", lambda: (rows, {}))
    monkeypatch.setattr(ls, "qualifying", lambda *args, **kwargs: True)

    repo_ledger_before = ls.LEDGER_PATH.read_text(encoding="utf-8")
    out = tmp_path / "live.json"
    output = ls.run(summary_path=summary_path, out_path=out)
    ledger_path = tmp_path / "live-signal-ledger.json"
    assert ledger_path.exists()
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert len(ledger["signals"]) == 2
    assert all(r["tracking_status"] == "WAITING_ENTRY" for r in ledger["signals"])
    assert output["live_signal_ledger"]["path"] == str(ledger_path)
    assert output["live_signal_ledger"]["total_n"] == 2
    # 테스트 실행이 저장소의 실제 기록부 파일을 건드리지 않는다.
    assert ls.LEDGER_PATH.read_text(encoding="utf-8") == repo_ledger_before
    # 기록부 각 줄의 등급이 분해의 🟡 관심/🟢 매수 수와 일치한다.
    buy_from_ledger = sum(1 for r in ledger["signals"] if r["grade"] == L.GRADE_BUY)
    watch_from_ledger = sum(1 for r in ledger["signals"] if r["grade"] == L.GRADE_WATCH)
    assert buy_from_ledger == output["screening_breakdown"]["buy_n"]
    assert watch_from_ledger == output["screening_breakdown"]["watch_n"]


def test_panels_render_empty_and_filled_ledger_without_error(tmp_path):
    from streamlit.testing.v1 import AppTest
    repo = os.getcwd()
    script = tmp_path / "ledger_app.py"
    script.write_text(
        "import sys\n"
        f"sys.path.insert(0, {repo!r})\n"
        "import streamlit as st\n"
        "import live_panels\n"
        f"live_panels.render_signal_ledger(st, path={str(tmp_path / 'ledger.json')!r})\n",
        encoding="utf-8")
    # 기록부 파일이 아직 없으면 '0건'으로 꾸며 내지 않고 읽기 실패 경고를 띄운다(2026-12-23 계약).
    at = AppTest.from_file(str(script), default_timeout=30).run()
    assert not at.exception, [str(x.message) for x in at.exception]
    assert any("기록부 읽기 실패" in str(x.value) for x in at.warning)
    assert not at.dataframe

    # 신호가 생기면 요약·목록 표가 그려진다.
    output = _output({"KOSPI": [_row("000001", buy=True, date="2026-12-18")]})
    frame = _frame([100] * 12, start="2026-12-01")
    L.update_ledger(output, frames={"000001": frame}, ledger_path=tmp_path / "ledger.json",
                    now="2026-12-18 20:00")
    at = AppTest.from_file(str(script), default_timeout=30).run()
    assert not at.exception, [str(x.message) for x in at.exception]
    assert len(at.dataframe) == 2
    titles = [str(x.value) for x in at.markdown]
    assert any("등급별 요약" in title for title in titles)
    assert any("누적 신호 목록" in title for title in titles)


def test_panel_tables_separate_direction_and_entry_return():
    frame = _frame([100, 104, 104, 104, 104, 108, 108, 108, 108, 108, 112, 112],
                   opens=[100, 102] + [104] * 10)
    signal_day = str(frame.index[0].date())
    row = _row("000001", buy=True, date=signal_day)
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "ledger.json")
        ledger = L.update_ledger(_output({"KOSPI": [row]}, bar=signal_day),
                                 frames={"000001": frame},
                                 ledger_path=path, now="2027-01-01 20:00")
    summary_table = live_panels.ledger_summary_table(ledger["summary"])
    assert "방향 적중 10일" in summary_table.columns and "실제 매수 10일 평균" in summary_table.columns
    buy = summary_table.iloc[0]
    assert buy["등급"] == L.GRADE_BUY and buy["누적 기록"] == 1
    assert buy["방향 적중 10일"].startswith("100.0%")
    signals = live_panels.ledger_signals_table(ledger["signals"])
    assert signals.iloc[0]["진입 기준가(익일 시초)"] == "102.00"
    assert signals.iloc[0]["10일 방향"] == "+12.00%"
    assert signals.iloc[0]["10일 진입 수익률"] == "+9.80%"
