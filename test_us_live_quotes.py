"""미국장 실시간 시세·야간 급락 경고·나스닥100 연구 재계산 테스트 (네트워크 없음).

지키려는 것:
  1. 등락률은 '직전 정규장 종가'(마지막으로 끝난 16:00 ET) 대비로 계산한다. 장중이면 그 전날
     종가, 애프터아워면 그날 종가가 기준선이다.
  2. 야간·휴장으로 체결이 비면 직전 정규장 종가로 폴백하고, 그 사실을 문구에 남긴다.
  3. 급락 경고는 지금 진행 중인 값일 때만 켜고, 오래된 값이면 경고 대신 참고 문구만 남긴다.
  4. 실시간 재계산은 일봉 사본만 바꾸고 원본은 건드리지 않는다.
  5. 어떤 경우에도 예외로 화면을 멈추지 않는다(조회 실패는 상태로만 알린다).
"""
import numpy as np
import pandas as pd

import us_live_quotes as U


def _daily(closes, end="2026-12-04"):
    index = pd.bdate_range(end=end, periods=len(closes))
    close = np.asarray(closes, dtype=float)
    return pd.DataFrame({"Open": close, "High": close * 1.002,
                         "Low": close * 0.998, "Close": close,
                         "Volume": 1_000_000.0}, index=index)


def _intraday(points):
    """points = [(ET 시각 문자열, 가격), ...] → 1분봉 프레임(tz-aware ET)."""
    index = pd.DatetimeIndex([pd.Timestamp(t).tz_localize("America/New_York") for t, _ in points])
    close = np.asarray([p for _, p in points], dtype=float)
    return pd.DataFrame({"Open": close, "High": close * 1.001,
                         "Low": close * 0.999, "Close": close,
                         "Volume": 10_000.0}, index=index)


def test_session_labels():
    assert U.session_label("2026-12-04 03:00") == "야간(장외)"
    assert U.session_label("2026-12-04 05:00") == "프리마켓"
    assert U.session_label("2026-12-04 10:00") == "정규장"
    assert U.session_label("2026-12-04 16:30") == "애프터아워"
    assert U.session_label("2026-12-04 21:00") == "야간(장외)"


def test_regular_session_uses_previous_close_as_baseline():
    """장중(10:00 ET)에는 오늘 일봉이 임시값이므로 기준선은 그 전날 종가다."""
    daily = _daily([100, 100, 100, 100, 99])   # 마지막 봉 = 오늘 장중 임시 종가
    intraday = _intraday([("2026-12-04 09:31", 100.0), ("2026-12-04 10:00", 102.0)])
    quote = U.build_quote("QQQ", daily, intraday, now="2026-12-04 10:05")
    assert quote["status"] == "ok"
    assert quote["regular_close"] == 100.0, quote["regular_close"]
    assert quote["regular_close_date"] == "2026-12-03"
    assert quote["price"] == 102.0
    assert quote["price_change_pct"] == 2.0
    assert quote["session"] == "정규장" and quote["is_live"] is True
    assert quote["regular_change_pct"] == 0.0


def test_after_hours_uses_todays_close_as_baseline():
    daily = _daily([100, 100, 100, 101, 100])
    intraday = _intraday([("2026-12-04 10:00", 100.0), ("2026-12-04 17:00", 97.0)])
    quote = U.build_quote("SOXL", daily, intraday, now="2026-12-04 17:05")
    assert quote["regular_close"] == 100.0
    assert quote["regular_close_date"] == "2026-12-04"
    assert quote["price_change_pct"] == -3.0
    assert quote["session"] == "애프터아워"


def test_extended_session_gaps_are_split_by_time():
    """20:00 ET 이후 30분 이상 끊긴 봉은 새 세션으로 보고 마지막 세션만 집계한다."""
    intraday = _intraday([("2026-12-04 16:00", 100.0), ("2026-12-04 16:59", 101.0),
                          ("2026-12-04 20:30", 103.0), ("2026-12-04 20:45", 104.0)])
    session = U._current_session_frame(intraday)
    assert len(session) == 2, len(session)
    assert float(session["Close"].iloc[-1]) == 104.0
    assert float(session["High"].max()) >= 104.0


def test_missing_intraday_falls_back_to_regular_close():
    daily = _daily([100, 100, 100, 100, 100])
    quote = U.build_quote("QLD", daily, None, now="2026-12-05 10:00")  # 토요일
    assert quote["status"] == "fallback"
    assert quote["price"] == 100.0
    assert quote["price_change_pct"] is None
    assert "직전 정규장 종가" in quote["session"]
    assert "대체" in quote["note"]


def test_stale_quote_is_not_live():
    daily = _daily([100, 100, 100, 100, 100])
    intraday = _intraday([("2026-12-04 19:58", 100.0), ("2026-12-04 19:59", 100.5)])
    quote = U.build_quote("QQQ", daily, intraday, now="2026-12-05 10:00")
    assert quote["is_live"] is False
    assert "마지막 체결" in quote["session"]
    assert "분 전" in quote["note"]


def _quote(code, pct, live=True, session="야간(장외)", kst="12-07 11:05"):
    return {"ticker": code, "price": 100.0 * (1 + pct / 100), "price_change_pct": pct,
            "session": session, "is_live": live, "price_time_kst": kst}


def test_night_alert_thresholds():
    alert = U.night_alert({"QQQ": _quote("QQQ", -3.2), "QLD": _quote("QLD", -6.6),
                           "SOXL": _quote("SOXL", -9.4)})
    assert alert["active"] is True
    assert "국내 매수 진입 주의" in alert["headline"]
    assert "QQQ -3.20%" in alert["headline"]
    assert "직전 정규장 종가 대비" in alert["detail"]

    assert U.night_alert({"QQQ": _quote("QQQ", -2.9)})["active"] is False
    assert U.night_alert({"QQQ": _quote("QQQ", -3.0)})["active"] is True   # 경계 포함


def test_night_alert_uses_leveraged_equivalent_and_names_it():
    only_qld = U.night_alert({"QQQ": _quote("QQQ", -1.5), "QLD": _quote("QLD", -6.4)})
    assert only_qld["active"] is True
    assert "QLD -6.40%" in only_qld["headline"]
    assert "나스닥100 -3.0% 상당" in only_qld["detail"]

    qqq_ok_qld_small = U.night_alert({"QQQ": _quote("QQQ", -1.5), "QLD": _quote("QLD", -5.0)})
    assert qqq_ok_qld_small["active"] is False


def test_night_alert_ignores_stale_quotes():
    stale = {"QQQ": _quote("QQQ", -5.0, live=False, session="애프터아워 마지막 체결")}
    alert = U.night_alert(stale)
    assert alert["active"] is False
    assert "경고를 켜지 않았습니다" in alert["stale_text"]


def test_night_alert_without_quotes_is_quiet():
    assert U.night_alert({})["active"] is False
    assert U.night_alert(None)["active"] is False


def test_updated_frame_appends_and_keeps_original():
    frame = _daily([100, 101, 102])
    quote = {"ticker": "AAPL", "price": 103.0, "session_date": "2026-12-07",
             "session_high": 103.5, "session_low": 101.8, "session_open": 102.2,
             "session_volume": 123456.0}
    live = U.updated_frame(frame, quote)
    assert len(live) == len(frame) + 1
    assert float(live["Close"].iloc[-1]) == 103.0
    assert float(live["High"].iloc[-1]) == 103.5
    assert float(live["Volume"].iloc[-1]) == 123456.0
    assert len(frame) == 3 and float(frame["Close"].iloc[-1]) == 102.0  # 원본 유지


def test_updated_frame_replaces_same_day_bar():
    frame = _daily([100, 101, 102])
    quote = {"ticker": "AAPL", "price": 99.0, "session_date": "2026-12-04",
             "session_high": 99.5, "session_low": 98.0}
    live = U.updated_frame(frame, quote)
    assert len(live) == 3
    assert float(live["Close"].iloc[-1]) == 99.0
    assert float(live["High"].iloc[-1]) == float(frame["High"].iloc[-1])   # 기존 고가 유지
    assert float(live["Low"].iloc[-1]) == 98.0


def test_updated_frame_without_price_is_noop():
    frame = _daily([100, 101, 102])
    same = U.updated_frame(frame, {"ticker": "AAPL"})
    assert same is frame


def test_live_gate_bypasses_requests():
    """조회가 실패해도 예외 없이 상태만 돌아온다(화면이 멈추지 않는다)."""
    def failing(*_args, **_kwargs):
        raise RuntimeError("network down")
    snapshot = U.fetch_quotes(["QQQ"], downloader=failing, timeout_s=5)
    assert snapshot["status"] == "unavailable"
    assert "network down" in snapshot["error"]
    assert snapshot["quotes"]["QQQ"]["status"] == "unavailable"
    assert U.night_alert(snapshot["quotes"])["active"] is False


def test_fetch_quotes_builds_expected_snapshot():
    daily = _daily([100, 100, 100, 100, 100])
    intraday = _intraday([("2026-12-04 10:00", 101.0), ("2026-12-04 10:01", 102.0)])

    def downloader(codes, *, interval, **_kwargs):
        frame = daily if interval == "1d" else intraday
        return pd.concat({code: frame for code in codes}, axis=1)

    snapshot = U.fetch_quotes(["QQQ"], downloader=downloader, now="2026-12-04 10:05", timeout_s=10)
    assert snapshot["status"] == "ok", snapshot
    assert snapshot["quotes"]["QQQ"]["price"] == 102.0
    assert snapshot["as_of_kst"] == "12-05 00:01"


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


def test_index_row_reflects_live_price():
    index = _index_frame()
    base = U.index_row(index)
    up = float(index["Close"].iloc[-1]) * 1.01
    live = U.index_row(index, {"price": up, "session_date": str(index.index[-1].date()),
                               "session_high": up, "session_low": up})
    assert base and live
    assert live["idx_ret20"] > base["idx_ret20"]   # 야간 상승은 20일 수익률을 올린다
    assert live["bar_date"] == base["bar_date"]


def test_live_verdict_uses_live_price():
    """확정 일봉으로는 통과하는 눌림 신호가, 야간 가격이 크게 오르면 미통과로 바뀐다."""
    frame = _trend_frame()
    index = _index_frame()
    idx_row = U.index_row(index)
    last_day = str(frame.index[-1].date())

    def quote(price):
        return {"ticker": "AAPL", "price": price, "session_date": last_day,
                "session_high": price * 1.002, "session_low": price * 0.998,
                "session_open": price, "session_volume": 1_000_000.0,
                "price_change_pct": 0.0, "price_time_kst": "12-07 11:05"}

    last_close = float(frame["Close"].iloc[-1])
    daily = U.live_verdict(frame, quote(last_close), idx_row)
    assert daily["state"] == "통과", daily

    higher = U.live_verdict(frame, quote(last_close * 1.04), idx_row)
    assert higher["state"] == "미통과", higher      # 20일선 위로 올라서면 눌림 조건이 아니다

    lower = U.live_verdict(frame, quote(last_close * 0.97), idx_row)
    assert lower["state"] == "미통과", lower        # 전일 종가 아래로 내리면 반등 조건이 아니다


def test_research_rows_and_labels():
    frame = _trend_frame()
    idx_row = U.index_row(_index_frame())
    last_day = str(frame.index[-1].date())
    price = float(frame["Close"].iloc[-1])
    quotes = {"AAPL": {"ticker": "AAPL", "price": price, "session_date": last_day,
                       "session_high": price, "session_low": price, "session_open": price,
                       "price_change_pct": 1.25, "price_time_kst": "12-07 11:05"},
              "MSFT": None}
    rows = U.research_rows(["AAPL", "MSFT"], stocks={"AAPL": frame}, quotes=quotes, idx_row=idx_row)
    assert rows[0]["코드"] == "AAPL"
    assert "야간 +1.25%" in rows[0]["실시간 연구 판정"]
    assert rows[1]["실시간 연구 판정"] == "실시간 시세 없음"
    assert len(U.research_rows(["AAPL"] * 3, stocks={"AAPL": frame}, quotes=quotes, idx_row=idx_row)) == 1


def test_quote_text_helpers():
    assert U.quote_line({"ticker": "QQQ", "price": 647.611, "price_change_pct": -1.04}) == "QQQ 647.61 (-1.04%)"
    assert U.quote_line({"ticker": "QQQ"}) == "QQQ —"
    table = U.quote_table({"QQQ": _quote("QQQ", -3.2)})
    assert list(table["티커"]) == ["QQQ", "QLD", "SOXL"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("us_live_quotes tests passed")


def test_missing_latest_daily_close_is_not_replaced_with_prior_session():
    daily = _daily([100, 100, 100, 100, float("nan")])
    intraday = _intraday([("2026-12-04 15:59",85),("2026-12-07 05:00",84)])
    quote=U.build_quote("SOXL",daily,intraday,now="2026-12-07 05:01")
    assert quote["price"]==84
    assert quote["regular_close_date"]=="2026-12-04"
    assert quote["regular_close"] is None and quote["price_change_pct"] is None
    assert not U.night_alert({"SOXL":quote})["active"]
