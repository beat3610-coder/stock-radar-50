"""수급 결측 투명 표기(D-1_FALLBACK, 관측 로그 전용) 회귀 테스트 (네트워크 없음).

지키려는 것:
  1. 신호일 기관 5일 수급이 결측이면 판정(inst_buy·s_plus)은 현행대로 미달을 유지한다
     (이 값으로 🟢 매수 승격 없음).
  2. 그 행의 elite에 직전 확정치(`inst_buy_d1_fallback`)·기준일·사유
     (`D-1_FALLBACK: 당일 수급 미공표`)를 함께 남긴다.
  3. 표시 문장(failed_text)과 실전 신호 기록부 레코드에도 같은 값·사유가 남는다.
"""
import numpy as np
import pandas as pd
import pytest

import live_screen as ls
import s_plus_pattern as sp
import strict_json
from live_signal_ledger import GRADE_WATCH, new_record


def _frame_and_flow(last_flow_day_offset=1):
    dates = pd.bdate_range("2026-01-01", periods=140)
    close = np.linspace(80.0, 100.0, 140)
    close[-1] = 99.9                      # 60일 고점 대비 -0.1% (조건 안)
    volume = np.full(140, 1000.0)
    volume[-1] = 2400.0                   # 20일 평균의 2.4배 (조건 안)
    frame = pd.DataFrame({"Close": close, "High": close * 1.01,
                          "ATR": np.full(140, 2.0), "RSI": np.full(140, 60.0),
                          "ADX": np.full(140, 25.0), "MA200": np.full(140, 90.0),
                          "Volume": volume}, index=dates)
    flow_dates = dates[:-last_flow_day_offset] if last_flow_day_offset else dates
    flow = pd.DataFrame({"institution_net_shares": np.full(len(flow_dates), 1000.0)},
                        index=flow_dates)
    return frame, dates, flow


def test_missing_signal_day_flow_records_d1_fallback_but_never_promotes():
    frame, dates, flow = _frame_and_flow(last_flow_day_offset=1)   # 신호일 수급 미공표
    elite = sp.measure_frame(frame, len(frame) - 1, flow)

    assert elite["near_high"] is True and elite["volume_strong"] is True
    assert elite["rsi_band"] is True
    assert elite["inst_buy"] is False          # 결측은 그대로 미달
    assert elite["s_plus"] is False            # 🟢 매수로 승격되지 않는다
    assert "inst_buy" in elite["missing"]

    expected = sp.flow_inst_5d(flow, frame["Close"], frame["Volume"], dates[-2])
    assert expected > 0
    assert elite["inst_buy_d1_fallback"] == pytest.approx(expected)
    assert elite["inst_buy_d1_fallback_date"] == str(dates[-2].date())
    assert elite["inst_buy_d1_fallback_reason"] == "D-1_FALLBACK: 당일 수급 미공표"

    text = sp.failed_text(elite)
    assert "기관 5일 순매수>0" in text
    assert "D-1_FALLBACK: 당일 수급 미공표" in text
    assert f"직전 확정치 {expected:+.2e}" in text and str(dates[-2].date()) in text
    assert sp.d1_fallback_text(elite) in text

    # strict JSON(스냅샷 저장 경로)으로 그대로 직렬화된다.
    encoded = strict_json.dumps(elite)
    assert "inst_buy_d1_fallback" in encoded
    assert "D-1_FALLBACK" in encoded


def test_present_signal_day_flow_gets_no_fallback_fields():
    frame, _, flow = _frame_and_flow(last_flow_day_offset=0)
    elite = sp.measure_frame(frame, len(frame) - 1, flow)
    assert elite["inst_buy"] is True and elite["s_plus"] is True
    assert "inst_buy_d1_fallback" not in elite
    assert sp.d1_fallback_text(elite) == ""
    assert sp.failed_text(elite) == ""


def test_negative_d1_is_only_logged_not_used_and_no_flow_means_no_fallback():
    frame, dates, flow = _frame_and_flow(last_flow_day_offset=1)
    flow["institution_net_shares"] = -1000.0
    elite = sp.measure_frame(frame, len(frame) - 1, flow)
    assert elite["inst_buy"] is False and elite["s_plus"] is False
    negative = sp.flow_inst_5d(flow, frame["Close"], frame["Volume"], dates[-2])
    assert negative < 0
    assert elite["inst_buy_d1_fallback"] == pytest.approx(negative)
    assert f"{negative:+.2e}" in sp.d1_fallback_text(elite)

    no_flow = sp.measure_frame(frame, len(frame) - 1, None)
    assert no_flow["inst_buy"] is False and "inst_buy_d1_fallback" not in no_flow


def test_live_row_and_ledger_record_carry_the_observation_log():
    frame, dates, flow = _frame_and_flow(last_flow_day_offset=1)
    row = ls._row("005930", "KOSPI", "trend_breakout", len(frame) - 1, frame, frame,
                  {"features": {}}, {}, {}, {}, flow_frame=flow)
    elite = row["elite"]
    expected = sp.flow_inst_5d(flow, frame["Close"], frame["Volume"], dates[-2])
    assert elite["s_plus"] is False and elite["inst_buy"] is False
    assert elite["inst_buy_d1_fallback"] == pytest.approx(expected)
    assert elite["inst_buy_d1_fallback_reason"] == sp.D1_FALLBACK_REASON

    # B+D+E를 통과해도 기관 수급 결측은 S+ 미달 → 🟡 관심이다.
    row = {**row, "stages": {"B+D+E": {"accepted": True, "reason": None}}}
    record = new_record(row, "KOSPI", now="2026-12-24 20:00")
    assert record["grade"] == GRADE_WATCH                   # 🟢 매수 아님
    assert record["inst_buy_d1_fallback"] == pytest.approx(expected)
    assert record["inst_buy_d1_fallback_date"] == str(dates[-2].date())
    assert record["inst_buy_d1_fallback_reason"] == sp.D1_FALLBACK_REASON
    assert "D-1_FALLBACK: 당일 수급 미공표" in record["grade_reason"]
    assert "D-1_FALLBACK: 당일 수급 미공표" in record["s_plus_failed"]
