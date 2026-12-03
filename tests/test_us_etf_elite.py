import unittest

import numpy as np
import pandas as pd

import us_etf_elite_audit as u


def _uptrend_frame(n=320, start=100.0, step=0.25, dip_last=None):
    """Synthetic uptrend whose last bars can be pulled into a dip."""
    index = pd.date_range("2023-01-02", periods=n, freq="B")
    close = np.arange(n) * step + start
    if dip_last:
        close[-5:] = close[-6] + np.array(dip_last)
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(close, open_) * 1.004
    low = np.minimum(close, open_) * 0.996
    volume = np.full(n, 1000.0)
    volume[-1] = 900.0
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close,
                         "Volume": volume}, index=index)


def _row(**kw):
    base = {"ticker": "TEST", "signal_date": "2024-01-02", "entry_date": "2024-01-03",
            "exit_date": "2024-01-17", "net_pct": 1.0, "volume_ratio": 1.5, "rsi": 50.0,
            "dist60h": -1.0, "ma20_gap": -2.0, "atr_pct": 2.5, "idx_gap200": 5.0,
            "idx_ret20": -2.0, "rs60": 3.0, "ma200_gap": 20.0, "idx_ma200_rising": 1.0}
    base.update(kw)
    return base


class GateTest(unittest.TestCase):
    def test_stage_passes_when_every_condition_holds(self):
        stage = u.STAGES["NASDAQ100"]["DIP_deep_idxpb_band"]["gates"]
        self.assertTrue(u.gate_accepts(_row(), stage))

    def test_missing_values_fail_the_condition(self):
        stage = u.STAGES["NASDAQ100"]["DIP_deep_idxpb_band"]["gates"]
        for key in ("ma20_gap", "idx_gap200", "idx_ret20"):
            self.assertFalse(u.gate_accepts(_row(**{key: float("nan")}), stage), key)
        breakout = u.STAGES["NASDAQ100"]["BRK_kospi_shape"]["gates"]
        for key in ("volume_ratio", "dist60h", "rsi", "idx_gap200"):
            self.assertFalse(u.gate_accepts(_row(**{key: float("nan")}), breakout), key)

    def test_band_floor_rejects_a_crash(self):
        stage = u.STAGES["NASDAQ100"]["DIP_deep_idxpb_band"]["gates"]
        self.assertFalse(u.gate_accepts(_row(ma20_gap=-6.0), stage))
        self.assertFalse(u.gate_accepts(_row(ma20_gap=-1.0), stage))
        self.assertTrue(u.gate_accepts(_row(ma20_gap=-3.0), stage))

    def test_index_regime_requires_positive_gap(self):
        stage = u.STAGES["NASDAQ100"]["DIP_deep_idxpb_band"]["gates"]
        self.assertFalse(u.gate_accepts(_row(idx_gap200=-1.0), stage))

    def test_volume_and_rsi_gates(self):
        stage = {"volume_min": 1.2, "rsi": (50.0, 72.0)}
        self.assertTrue(u.gate_accepts(_row(volume_ratio=1.3, rsi=60.0), stage))
        self.assertFalse(u.gate_accepts(_row(volume_ratio=1.1, rsi=60.0), stage))
        self.assertFalse(u.gate_accepts(_row(volume_ratio=1.3, rsi=45.0), stage))
        self.assertFalse(u.gate_accepts(_row(volume_ratio=1.3, rsi=75.0), stage))


class ExitPlanTest(unittest.TestCase):
    def test_stop_respects_the_execution_cap(self):
        stop, take = u._exit_plan(100.0, 6.0, {"rr": 2.0, "stop_atr": 1.8, "hold": 10})
        self.assertLessEqual(100 * (100 - stop) / 100, u.MAX_STOP_PCT + 1e-9)
        self.assertGreater(take, 100.0)
        self.assertGreater((take - 100.0), (100.0 - stop))

    def test_target_is_reward_multiple_of_risk(self):
        stop, take = u._exit_plan(50.0, 1.0, {"rr": 1.5, "stop_atr": 1.0, "hold": 5})
        self.assertAlmostEqual(take - 50.0, 1.5 * (50.0 - stop), places=6)


class PeriodTest(unittest.TestCase):
    def test_windows(self):
        def period(entry, exit_):
            return u.period_of({"signal_date": "2016-01-05", "entry_date": entry, "exit_date": exit_})
        self.assertEqual(period("2020-06-01", "2020-06-15"), "development")
        self.assertEqual(period("2025-11-03", "2025-11-17"), "validation")
        self.assertEqual(period("2026-05-04", "2026-05-18"), "diagnostic")
        self.assertIsNone(period("2026-11-02", "2026-11-16"))
        # An entry inside the window whose exit falls outside is not counted.
        self.assertIsNone(period("2025-10-30", "2025-11-05"))


class OverlapTest(unittest.TestCase):
    def test_same_ticker_cannot_stack(self):
        trades = [
            {"ticker": "A", "entry_date": "2024-01-02", "exit_date": "2024-01-16", "net_pct": 1},
            {"ticker": "A", "entry_date": "2024-01-10", "exit_date": "2024-01-24", "net_pct": 2},
            {"ticker": "A", "entry_date": "2024-01-17", "exit_date": "2024-01-31", "net_pct": 3},
            {"ticker": "B", "entry_date": "2024-01-03", "exit_date": "2024-01-17", "net_pct": 4},
        ]
        kept = u.resolve_non_overlapping(trades)
        self.assertEqual([(t["ticker"], t["entry_date"]) for t in kept],
                         [("A", "2024-01-02"), ("B", "2024-01-03"), ("A", "2024-01-17")])


class SummaryTest(unittest.TestCase):
    def test_empty(self):
        result = u.summarise([])
        self.assertEqual(result["trades"], 0)
        self.assertIsNone(result["win_rate_pct"])
        self.assertIsNone(result["wilson_lb_pct"])

    def test_wilson_below_raw_rate(self):
        self.assertLess(u.wilson_lower_bound(55, 100), 55.0)
        self.assertGreater(u.wilson_lower_bound(55, 100), 45.0)
        self.assertIsNone(u.wilson_lower_bound(0, 0))


class ClassifyTest(unittest.TestCase):
    def test_clear_dip_in_uptrend_signals(self):
        frame = _uptrend_frame(dip_last=[0.4, 0.2, -0.3, -0.6, 0.9])
        verdict = u.classify_latest(frame, {"idx_gap200": 5.0, "idx_ret20": -2.0,
                                            "idx_ma200_rising": 1.0})
        self.assertIn("signal", verdict)
        self.assertIn("reason", verdict)

    def test_missing_index_row_fails_closed(self):
        frame = _uptrend_frame(dip_last=[0.4, 0.2, -0.3, -0.6, 0.9])
        verdict = u.classify_latest(frame, {})
        self.assertFalse(verdict["signal"])

    def test_flat_history_has_no_signal(self):
        index = pd.date_range("2023-01-02", periods=320, freq="B")
        flat = pd.DataFrame({"Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.0,
                             "Volume": 1000.0}, index=index)
        verdict = u.classify_latest(flat, {"idx_gap200": 5.0, "idx_ret20": -2.0})
        self.assertFalse(verdict["signal"])


if __name__ == "__main__":
    unittest.main()
