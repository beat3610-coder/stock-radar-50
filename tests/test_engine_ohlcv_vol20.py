"""engine.normalize() 최신 행 검증 + VOL20 직전 20거래일 평균 회귀 테스트 (네트워크 없음)."""
import numpy as np
import pandas as pd
import pytest

from engine import compute, evaluate, normalize


def _frame(n=260):
    index = pd.bdate_range("2025-01-02", periods=n)
    close = 100 + np.arange(n) * 0.1 + np.sin(np.arange(n) / 7.0) * 2.0
    return pd.DataFrame({"Open": close - 0.2, "High": close + 1.2,
                         "Low": close - 1.5, "Close": close,
                         "Volume": 10000 + np.arange(n) * 10.0}, index=index)


@pytest.mark.parametrize("column,value", [
    ("Close", 0.0), ("Close", -5.0), ("Open", 0.0), ("Low", -1.0),
    ("Volume", -1.0), ("Close", np.nan), ("High", np.nan), ("Volume", np.nan),
])
def test_broken_latest_bar_raises_instead_of_being_silently_dropped(column, value):
    frame = _frame()
    frame.iloc[-1, frame.columns.get_loc(column)] = value
    with pytest.raises(ValueError, match="최신"):
        normalize(frame)
    with pytest.raises(ValueError, match="최신"):
        compute(frame)


def test_latest_high_below_low_raises():
    frame = _frame()
    frame.iloc[-1, frame.columns.get_loc("High")] = frame.iloc[-1]["Low"] - 1
    with pytest.raises(ValueError, match="최신"):
        normalize(frame)


def test_latest_open_close_outside_high_low_raises():
    frame = _frame()
    frame.iloc[-1, frame.columns.get_loc("Close")] = frame.iloc[-1]["High"] + 1
    with pytest.raises(ValueError, match="고가/저가"):
        normalize(frame)
    frame = _frame()
    frame.iloc[-1, frame.columns.get_loc("Open")] = frame.iloc[-1]["Low"] - 1
    with pytest.raises(ValueError, match="고가/저가"):
        normalize(frame)


def test_unsorted_input_still_checks_the_true_latest_date():
    """행 순서가 뒤섞여도 정렬 후 날짜상 마지막 행을 검사해야 한다."""
    frame = _frame().sample(frac=1.0, random_state=7)
    latest_date = frame.index.max()
    frame.loc[latest_date, "Close"] = 0.0
    with pytest.raises(ValueError, match="최신"):
        normalize(frame)


def test_past_outliers_still_follow_the_existing_filter_policy():
    frame = _frame()
    frame.iloc[10, frame.columns.get_loc("Close")] = 0.0      # 과거 비정상 행 → 제거
    out = normalize(frame)
    assert out.index[-1] == frame.index[-1]                    # 최신 행은 그대로 남는다
    assert out.Close.iloc[-1] == pytest.approx(frame.Close.iloc[-1])
    assert len(out) == len(frame) - 1


def test_more_than_two_percent_past_outliers_still_raises():
    frame = _frame()
    bad = frame.index[5:12]                                    # 260행 중 7행(>2%)
    frame.loc[bad, "Open"] = frame.loc[bad, "High"] + 5
    with pytest.raises(ValueError, match="2% 초과"):
        normalize(frame)


def test_vol20_excludes_today_volume():
    frame = _frame()
    frame.iloc[-1, frame.columns.get_loc("Volume")] = 90000.0  # 당일 거래량 급증
    x = compute(frame)
    prior20 = frame.Volume.iloc[-21:-1].mean()                 # 직전 20거래일만
    including_today = frame.Volume.iloc[-20:].mean()           # 예전 공식(당일 포함)
    assert prior20 != pytest.approx(including_today)
    assert x.VOL20.iloc[-1] == pytest.approx(prior20)
    assert x.VOL20.iloc[-1] != pytest.approx(including_today)


def test_evaluate_volume_ratio_compares_today_to_prior_20_day_average():
    frame = _frame()
    frame.iloc[-1, frame.columns.get_loc("Volume")] = 30000.0
    x = compute(frame)
    r = evaluate(x, market="US", flow=None)
    prior20 = frame.Volume.iloc[-21:-1].mean()
    assert r["volume_avg20"] == pytest.approx(prior20)
    assert r["volratio"] == pytest.approx(30000.0 / prior20)
