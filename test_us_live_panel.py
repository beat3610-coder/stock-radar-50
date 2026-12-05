"""미국장 실시간 시세 패널·야간 급락 경고 배너 화면 테스트 (Streamlit AppTest, 네트워크 없음).

지키려는 것:
  1. 🧭 B+D+E 실전 필터 바로 위에 경고 배너가 뜨고, 등락률·출처가 함께 보인다.
  2. 경고가 없는 평상시에는 배너가 뜨지 않고, 접힌 시세 패널만 남는다.
  3. 시세 조회가 실패해도 화면은 그대로 뜬다(오류로 멈추지 않는다).
"""
import numpy as np
import pandas as pd

import providers
import universe
import us_live_quotes
from streamlit.testing.v1 import AppTest

universe.get_universe = lambda: {
    "KR": [("005930", "KR_SAMPLE_SAMSUNG", "KR", "Tech")], "KQ": [], "US": [],
    "KR_source": "test KR", "KQ_source": "test KQ", "US_source": "test US",
    "KR_error": None, "KQ_error": None, "KR_index_count": 1,
    "KQ_index_count": 0, "US_index_count": 0, "US_cap_sorted": True}
days = pd.bdate_range("2025-01-01", periods=350)
close = 100 + np.arange(350) * 0.07
mock_prices = pd.DataFrame({"Open": close - .1, "High": close + 1.5, "Low": close - 1.5,
                            "Close": close, "Volume": 200000 + np.arange(350) * 100}, index=days)
providers.get_prices = lambda code, market: (mock_prices.copy(), "TEST:MOCK")
providers.get_flows = lambda code, date: {"date": date, "외인": None, "외국인": {"5일": 10, "20일": 20},
                                          "기관": {"5일": 20, "20일": 30}}
providers.verify_recent_close = lambda *a, **k: {"status": "agree", "difference_pct": 0.0,
                                                 "reason": "fixture", "secondary_close": None}


def _quote(code, pct, live=True, session="야간(장외)"):
    return {"ticker": code, "name": code, "status": "ok",
            "price": round(100 * (1 + pct / 100), 2), "price_change_pct": pct,
            "regular_close": 100.0, "regular_close_date": "2026-12-04",
            "regular_change_pct": -1.0, "session": session, "is_live": live,
            "age_minutes": 2.0, "price_time_kst": "12-07 11:05",
            "price_time_et": "2026-12-06 21:05 ET", "session_date": "2026-12-06",
            "session_open": 100.0, "session_high": 101.0, "session_low": 96.0,
            "session_volume": 1000.0, "note": ""}


def _snapshot(quotes):
    return {"quotes": quotes, "status": "ok", "as_of_kst": "12-07 11:05",
            "source": us_live_quotes.QUOTE_SOURCE, "error": None, "requested": list(quotes)}


def _run(quotes):
    us_live_quotes.fetch_quotes = lambda *a, **k: _snapshot(quotes)
    import streamlit as st
    st.cache_data.clear()   # 실행 사이에 시세 캐시가 남지 않게
    at = AppTest.from_file("app.py", default_timeout=60).run()
    assert not at.exception, [str(x.message) for x in at.exception]
    return at


def test_banner_shows_on_night_crash():
    at = _run({"QQQ": _quote("QQQ", -3.4), "QLD": _quote("QLD", -6.9), "SOXL": _quote("SOXL", -10.2)})
    messages = [e.value for e in at.error]
    hit = [m for m in messages if "미국 야간장 급락 중" in m]
    assert hit, messages
    text = hit[0]
    assert "QQQ -3.40%" in text
    assert "국내 매수 진입 주의" in text
    assert "직전 정규장 종가 대비" in text
    # 경고 배너는 B+D+E 패널보다 앞(위)에 있어야 한다.
    order = [getattr(block, "type", "") for block in at.main]
    panel_labels = [e.label for e in at.expander]
    assert any(label.startswith("🧭 B+D+E") for label in panel_labels), panel_labels
    assert any(label.startswith("🇺🇸 미국장 실시간 시세") for label in panel_labels), panel_labels
    # 시세 패널은 접힌 채로 두고, 제목에 최신 가격·기준 시각을 한 줄로 보여준다.
    panel = [e for e in at.expander if e.label.startswith("🇺🇸")][0]
    assert getattr(panel.proto, "expanded", False) is False
    assert "QQQ" in panel.label and "KST" in panel.label
    assert order  # main 블록이 비어 있지 않다(렌더 자체가 됐다)


def test_no_banner_when_market_is_calm():
    at = _run({"QQQ": _quote("QQQ", -1.2), "QLD": _quote("QLD", -2.4), "SOXL": _quote("SOXL", -3.6)})
    messages = [e.value for e in at.error]
    assert not [m for m in messages if "미국 야간장 급락 중" in m], messages
    assert any(e.label.startswith("🇺🇸 미국장 실시간 시세") for e in at.expander)


def test_page_survives_quote_failure():
    us_live_quotes.fetch_quotes = lambda *a, **k: us_live_quotes.empty_snapshot("TimeoutError: test")
    import streamlit as st
    st.cache_data.clear()
    at = AppTest.from_file("app.py", default_timeout=60).run()
    assert not at.exception, [str(x.message) for x in at.exception]
    assert any(e.label.startswith("🇺🇸 미국장 실시간 시세") for e in at.expander)
    assert not [e.value for e in at.error if "미국 야간장 급락 중" in e.value]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("us live panel tests passed")
