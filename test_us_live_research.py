"""나스닥100 연구 기준 실시간 재계산 화면 테스트 (Streamlit AppTest, 네트워크 없음).

지키려는 것:
  1. 미국장을 골라 분석하면 '🕒 실시간 재계산' 표가 뜨고, 야간 가격과 기준 시각이 보인다.
  2. 확정 일봉으로 통과한 종목이 야간 가격에서도 통과하면 🟢로, 조건을 벗어나면 ⚪로 바뀐다.
  3. 실시간 시세가 없어도 예외 없이 '실시간 시세 없음'으로 남는다.
"""
import numpy as np
import pandas as pd

import providers
import universe
import us_live_quotes
import us_research_badge
from streamlit.testing.v1 import AppTest

universe.get_universe = lambda: {
    "KR": [], "KQ": [],
    "US": [("NVDA", "US_SAMPLE_NVIDIA", "US", "Semis")],
    "KR_source": "test KR", "KQ_source": "test KQ", "US_source": "test US",
    "KR_error": None, "KQ_error": None, "KR_index_count": 0,
    "KQ_index_count": 0, "US_index_count": 1, "US_cap_sorted": True}


def _trend_frame(n=300, slope=1.004, down_n=6, down_step=0.992, bounce=1.005):
    days = pd.bdate_range("2025-09-01", periods=n)
    steps = np.concatenate([np.full(n - down_n - 1, slope),
                            np.full(down_n, down_step), np.array([bounce])])
    close = 100 * np.cumprod(steps)
    return pd.DataFrame({"Open": close * 0.999, "High": close * 1.004,
                         "Low": close * 0.996, "Close": close,
                         "Volume": 1_000_000.0}, index=days)


def _index_frame(n=300):
    days = pd.bdate_range("2020-01-01", periods=n)
    close = 100 * np.cumprod(np.concatenate([np.full(n - 20, 1.001), np.full(20, 0.9996)]))
    return pd.DataFrame({"Open": close, "High": close * 1.003,
                         "Low": close * 0.997, "Close": close,
                         "Volume": 1_000_000.0}, index=days)


STOCK = _trend_frame()
INDEX = _index_frame()
providers.get_prices = lambda code, market: (STOCK.copy(), "TEST:MOCK")
providers.get_flows = lambda code, date: {"date": date, "외국인": {"5일": 10, "20일": 20},
                                          "기관": {"5일": 20, "20일": 30}}
providers.verify_recent_close = lambda *a, **k: {"status": "agree", "difference_pct": 0.0,
                                                 "reason": "fixture", "secondary_close": None}
providers.get_market_series_bundle = lambda **kwargs: (
    {"QQQ": INDEX.copy(), "KOSPI": INDEX.copy()},
    {"QQQ": {"status": "ok", "source": "TEST"}, "KOSPI": {"status": "ok", "source": "TEST"}})


def _quote(code, price, pct):
    return {"ticker": code, "name": code, "status": "ok", "price": round(price, 2),
            "price_change_pct": pct, "regular_close": round(price, 2),
            "regular_close_date": "2026-12-04", "regular_change_pct": 0.0,
            "session": "야간(장외)", "is_live": True, "age_minutes": 2.0,
            "price_time_kst": "12-07 11:05", "price_time_et": "2026-12-06 21:05 ET",
            "session_date": str(STOCK.index[-1].date()), "session_open": round(price, 2),
            "session_high": round(price * 1.01, 2), "session_low": round(price * 0.99, 2),
            "session_volume": 900000.0, "note": ""}


def _run(quotes):
    import streamlit as st
    st.cache_data.clear()
    us_live_quotes.fetch_quotes = lambda *a, **k: {
        "quotes": quotes, "status": "ok", "as_of_kst": "12-07 11:05",
        "source": us_live_quotes.QUOTE_SOURCE, "error": None, "requested": list(quotes)}
    at = AppTest.from_file("app.py", default_timeout=90).run()
    assert not at.exception, [str(x.message) for x in at.exception]
    control = [x for x in at.get("segmented_control") if x.label == "분석할 시장 선택"][0]
    at = control.set_value("US").run()
    assert not at.exception, [str(x.message) for x in at.exception]
    run_button = [b for b in at.button if b.label == "▶ 다음 50종목 실제 시세 분석"][0]
    at = run_button.click().run()
    assert not at.exception, [str(x.message) for x in at.exception]
    return at


def _live_table(at):
    for frame in [d.value for d in at.dataframe]:
        columns = list(getattr(frame, "columns", []))
        if "실시간 연구 판정" in columns:
            return frame
    return None


def test_research_live_table_shows_night_price():
    last_close = float(STOCK["Close"].iloc[-1])
    quotes = {"QQQ": _quote("QQQ", float(INDEX["Close"].iloc[-1]), -0.4),
              "NVDA": _quote("NVDA", last_close * 1.002, 0.2)}
    at = _run(quotes)
    table = _live_table(at)
    assert table is not None, [list(getattr(d.value, "columns", [])) for d in at.dataframe]
    row = table.iloc[0]
    assert row["코드"] == "NVDA"
    assert row["기준 시각(KST)"] == "12-07 11:05"
    assert "야간 +0.20%" in row["실시간 연구 판정"], row["실시간 연구 판정"]
    assert row["실시간 연구 판정"].startswith("🟢"), row["실시간 연구 판정"]


def test_research_live_flips_when_night_price_breaks_the_rule():
    last_close = float(STOCK["Close"].iloc[-1])
    quotes = {"QQQ": _quote("QQQ", float(INDEX["Close"].iloc[-1]), -0.4),
              "NVDA": _quote("NVDA", last_close * 1.06, 6.0)}
    at = _run(quotes)
    table = _live_table(at)
    assert table is not None
    label = table.iloc[0]["실시간 연구 판정"]
    assert label.startswith("⚪"), label
    assert "미통과" in label, label


def test_research_live_without_quotes_stays_quiet():
    at = _run({})
    table = _live_table(at)
    assert table is not None
    assert table.iloc[0]["실시간 연구 판정"] == "실시간 시세 없음"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("us live research tests passed")
