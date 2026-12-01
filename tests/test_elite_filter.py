import unittest
import numpy as np
import pandas as pd

import elite_filter_audit as e


def _frame(n=200, price=100.0, volume=1000.0, last_volume=None):
    index = pd.date_range("2024-01-01", periods=n, freq="B")
    close = pd.Series(np.full(n, price), index=index)
    vol = pd.Series(np.full(n, volume), index=index)
    if last_volume is not None:
        vol.iloc[-1] = last_volume
    return pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99,
                         "Close": close, "Volume": vol}, index=index)


def _trade(**kw):
    base = {"ticker": "005930", "signal_date": "2024-06-03", "entry_date": "2024-06-04",
            "exit_date": "2024-06-14", "net_pct": 1.0, "market_regime": "RISK_ON"}
    base.update(kw)
    return base


class EliteFlagTest(unittest.TestCase):
    def test_core_requires_three_conditions(self):
        row = {"elite_dist_from_60d_high_pct": -1.0, "elite_volume_ratio": 1.5,
               "flow_inst_5d_to_turnover": 0.02, "signal_rsi": 60.0}
        self.assertTrue(e.elite_flags(row)["elite_core"])
        self.assertTrue(e.elite_flags(row)["elite_strict"])

    def test_missing_flow_is_not_elite(self):
        row = {"elite_dist_from_60d_high_pct": -1.0, "elite_volume_ratio": 1.5,
               "flow_inst_5d_to_turnover": float("nan")}
        flags = e.elite_flags(row)
        self.assertFalse(flags["elite_core"])
        self.assertFalse(flags["elite_strict"])

    def test_far_from_high_or_thin_volume_is_not_elite(self):
        base = {"elite_volume_ratio": 1.5, "flow_inst_5d_to_turnover": 0.02}
        self.assertFalse(e.elite_flags({**base, "elite_dist_from_60d_high_pct": -9.0})["elite_core"])
        self.assertFalse(e.elite_flags({**base, "elite_dist_from_60d_high_pct": -1.0,
                                        "elite_volume_ratio": 1.0})["elite_core"])

    def test_plus_requires_strong_volume(self):
        row = {"elite_dist_from_60d_high_pct": -1.0, "elite_volume_ratio": 1.5,
               "flow_inst_5d_to_turnover": 0.02, "signal_rsi": 60.0}
        self.assertFalse(e.elite_flags(row)["elite_plus"])
        row["elite_volume_ratio"] = 2.5
        self.assertTrue(e.elite_flags(row)["elite_plus"])

    def test_overbought_rsi_drops_strict_only(self):
        row = {"elite_dist_from_60d_high_pct": -1.0, "elite_volume_ratio": 1.5,
               "flow_inst_5d_to_turnover": 0.02, "signal_rsi": 80.0}
        self.assertTrue(e.elite_flags(row)["elite_core"])
        self.assertFalse(e.elite_flags(row)["elite_strict"])


class GateTest(unittest.TestCase):
    def test_disclosure_missing_rejects(self):
        self.assertTrue(e.disclosure_rejects({}, {}))
        self.assertTrue(e.disclosure_rejects({"disclosure_bad_60d": 1.0,
                                              "disclosure_periodic_days_since": 30.0}, {}))

    def test_disclosure_pass(self):
        row = {"disclosure_bad_60d": 0.0, "disclosure_periodic_days_since": 30.0}
        self.assertFalse(e.disclosure_rejects(row, {"disclosure_bad_60d_max": 10,
                                                     "disclosure_periodic_days_since_floor": 20}))

    def test_stage_matrix(self):
        elite = _trade(elite_flags={"elite_core": True, "elite_strict": True},
                       disclosure_bad_60d=0.0, disclosure_periodic_days_since=30.0)
        off = _trade(market_regime="RISK_OFF",
                     elite_flags={"elite_core": True, "elite_strict": True})
        self.assertTrue(e.stage_accepts(elite, "A"))
        self.assertFalse(e.stage_accepts(off, "B"))
        self.assertTrue(e.stage_accepts(elite, "B"))
        self.assertTrue(e.stage_accepts(elite, "ELITE"))
        self.assertTrue(e.stage_accepts(elite, "ELITE+D"))
        self.assertFalse(e.stage_accepts(elite, "ELITE+"))
        plain = _trade()
        self.assertFalse(e.stage_accepts(plain, "ELITE"))

    def test_unknown_stage_raises(self):
        with self.assertRaises(ValueError):
            e.stage_accepts(_trade(), "Z")


class FlowFeatureTest(unittest.TestCase):
    def test_turnover_normalized_flow(self):
        frame = _frame()
        flow = pd.DataFrame({"foreign_net_shares": np.full(200, 10.0),
                             "institution_net_shares": np.full(200, 20.0)},
                            index=frame.index)
        feats = e.flow_features(flow, frame, frame.index[-1])
        self.assertEqual(feats["flow_data_available"], 1.0)
        self.assertAlmostEqual(feats["flow_inst_5d_to_turnover"], 100.0 / (100.0 * 1000.0))

    def test_missing_flow_frame(self):
        feats = e.flow_features(None, _frame(), "2024-06-03")
        self.assertEqual(feats["flow_data_available"], 0.0)
        self.assertTrue(np.isnan(feats["flow_inst_5d_to_turnover"]))


class PeriodTest(unittest.TestCase):
    def test_windows(self):
        dev = _trade(signal_date="2024-06-03", entry_date="2024-06-04", exit_date="2024-06-14")
        val = _trade(signal_date="2025-12-01", entry_date="2025-12-02", exit_date="2025-12-12")
        diag = _trade(signal_date="2026-05-01", entry_date="2026-05-02", exit_date="2026-05-12")
        rows = [dev, val, diag]
        self.assertEqual(e._period(rows, "development"), [dev])
        self.assertEqual(e._period(rows, "validation"), [val])
        self.assertEqual(e._period(rows, "diagnostic"), [diag])

    def test_overlap_resolution_keeps_first_per_ticker(self):
        first = _trade(entry_date="2024-06-04", exit_date="2024-06-14")
        second = _trade(entry_date="2024-06-10", exit_date="2024-06-20", net_pct=5.0)
        other = _trade(ticker="000660", entry_date="2024-06-10", exit_date="2024-06-20")
        chosen = e._resolve_non_overlapping([first, second, other])
        self.assertEqual(len(chosen), 2)
        self.assertIn(first, chosen)


class ReportTest(unittest.TestCase):
    def test_stage_report_and_recent_signal(self):
        rows = []
        for i in range(40):
            rows.append(_trade(ticker=f"{i:06d}", entry_date=f"2024-{1 + i % 9:02d}-{1 + i % 25:02d}",
                               signal_date=f"2024-{1 + i % 9:02d}-{1 + i % 25:02d}",
                               exit_date=f"2024-{1 + i % 9:02d}-{26 + i % 3:02d}",
                               elite_flags={"elite_core": i % 2 == 0, "elite_strict": i % 4 == 0},
                               disclosure_bad_60d=0.0, disclosure_periodic_days_since=30.0,
                               net_pct=2.0 if i % 3 else -1.0, market_regime="RISK_ON"))
        report = e._cohort_report(rows, {}, {})
        self.assertEqual(report["stages"]["A"]["all_history"]["trades"], 40)
        self.assertGreaterEqual(report["stages"]["ELITE"]["all_history"]["trades"], 1)
        recent = e._recent_signal(rows)
        self.assertEqual(recent["status"], "EVALUATED")
        self.assertIn("승률", recent["display"])


if __name__ == "__main__":
    unittest.main()


class UpGateTest(unittest.TestCase):
    def _row(self, p_up=0.5, volume=2.5, rsi=60.0):
        return {"elite_dist_from_60d_high_pct": -1.0, "elite_volume_ratio": volume,
                "flow_inst_5d_to_turnover": 0.02, "signal_rsi": rsi,
                "market_regime": "RISK_ON", "up_p_up_raw": p_up,
                "disclosure_bad_60d": 0.0, "disclosure_periodic_days_since": 90.0}

    def test_missing_probability_rejects(self):
        self.assertFalse(e.up_gate_accepts({"up_p_up_raw": float("nan")}))
        self.assertFalse(e.up_gate_accepts({}))
        self.assertFalse(e.up_gate_accepts({"up_p_up_raw": 0.39}))
        self.assertTrue(e.up_gate_accepts({"up_p_up_raw": 0.40}))

    def test_wide_flag_needs_1_8_volume(self):
        self.assertTrue(e.elite_flags(self._row(volume=1.85))["elite_wide"])
        self.assertFalse(e.elite_flags(self._row(volume=1.7))["elite_wide"])
        self.assertFalse(e.elite_flags(self._row(volume=1.85))["elite_plus"])

    def test_up_gate_stages(self):
        good = self._row()
        self.assertTrue(e.stage_accepts(good, "ELITE-S+UP"))
        self.assertTrue(e.stage_accepts(good, "ELITE-W+UP"))
        self.assertTrue(e.stage_accepts(good, "ELITE-W+UP+D", {}, {}))
        low = self._row(p_up=0.30)
        self.assertFalse(e.stage_accepts(low, "ELITE-S+UP"))
        self.assertFalse(e.stage_accepts(low, "ELITE-W+UP"))
        self.assertTrue(e.stage_accepts(low, "ELITE-W"))
