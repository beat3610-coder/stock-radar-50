import unittest

import numpy as np

import down_timing_research as R


class DownTimingResearchTests(unittest.TestCase):
    def test_rank_auc_reads_the_direction_of_the_ordering(self):
        # Positives with the lowest values sit at the bottom of the ranking.
        self.assertAlmostEqual(R.rank_auc([1, 2, 3, 4], [True, True, False, False]), 0.0)
        self.assertAlmostEqual(R.rank_auc([4, 3, 2, 1], [True, True, False, False]), 1.0)

    def test_rank_auc_handles_ties_and_degenerate_input(self):
        self.assertAlmostEqual(R.rank_auc([1, 1, 1, 1], [True, False, True, False]), 0.5)
        self.assertIsNone(R.rank_auc([1, 2], [True, True]))
        self.assertIsNone(R.rank_auc([None, float("nan")], [True, False]))

    def test_period_rows_require_a_label_matured_inside_the_period(self):
        rows = [
            {"horizon": 20, "entry_date": "2026-04-02", "label_available_date": "2026-04-30",
             "label_vol": "DOWN"},
            # label matures after the diagnostic window ends
            {"horizon": 20, "entry_date": "2026-10-20", "label_available_date": "2026-11-17",
             "label_vol": "DOWN"},
            # other horizon
            {"horizon": 10, "entry_date": "2026-04-02", "label_available_date": "2026-04-16",
             "label_vol": "UP"},
        ]
        picked = R.period_rows(rows, 20, "diagnostic")
        self.assertEqual(len(picked), 1)
        self.assertEqual(picked[0]["label_vol"], "DOWN")

    def test_quintile_table_orders_low_to_high(self):
        rows = [{"f": float(i), "label_vol": "DOWN" if i < 10 else "UP"} for i in range(100)]
        table = R.down_share_by_quintile(rows, "f")
        self.assertEqual(len(table), 5)
        self.assertEqual([t["down_share_pct"] for t in table], [50., 0., 0., 0., 0.])
        self.assertLess(table[0]["low"], table[-1]["high"])

    def test_verdict_needs_a_positive_edge_and_stability(self):
        report = {"features": {
            "no_signal": {"development_auc": 0.51, "yearly_sign_stability": 0.9,
                          "sign_flips_out_of_sample": False},
            "stable_signal": {"development_auc": 0.58, "yearly_sign_stability": 0.8,
                              "sign_flips_out_of_sample": False},
            "inverse_state": {"development_auc": 0.43, "yearly_sign_stability": 0.8,
                              "sign_flips_out_of_sample": False},
            "flips": {"development_auc": 0.60, "yearly_sign_stability": 0.8,
                      "sign_flips_out_of_sample": True},
        }}
        verdict = R.verdict(report)
        self.assertEqual(verdict["usable_features"], ["stable_signal"])
        self.assertEqual(verdict["stable_inverse_features"], ["inverse_state"])

    def test_study_reports_flat_development_signal(self):
        noise = np.random.default_rng(3610).permutation(300)
        rows = []
        for i in range(300):
            rows.append({"horizon": 20, "entry_date": "2024-06-03",
                         "label_available_date": "2024-07-01", "signal_date": "2024-06-03",
                         "label_vol": ("DOWN", "SIDEWAYS", "UP")[i % 3],
                         "market_index_ma60_gap_pct": float(noise[i])})
        report = R.study(rows, horizon=20, features=("market_index_ma60_gap_pct",))
        entry = report["features"]["market_index_ma60_gap_pct"]
        self.assertLess(abs(entry["development_auc"] - 0.5), 0.06)
        self.assertEqual(report["verdict"]["usable_features"], [])

    def test_year_sign_stability_counts_years(self):
        self.assertAlmostEqual(R._sign_stability({"2020": 0.6, "2021": 0.4, "2022": 0.7}, 0.55), 2 / 3)
        self.assertIsNone(R._sign_stability({}, 0.55))


if __name__ == "__main__":
    unittest.main()
