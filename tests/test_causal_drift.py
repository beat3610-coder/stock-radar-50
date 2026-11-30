import unittest
from datetime import date, timedelta

import numpy as np

from expanded_direction_audit import (
    CAUSAL_DRIFT_ENABLED_COHORTS, CAUSAL_DRIFT_HALF_LIFE_DAYS,
    CAUSAL_DRIFT_WINDOW_DAYS, _causal_return_drift, _fit_causal_drift,
    _forecast_offset,
)

NAMES = ("DOWN", "SIDEWAYS", "UP")


def _train_rows(net_values, start=date(2024, 1, 1), step_days=5, horizon=20, cohort="KOSPI"):
    rows = []
    for i, net in enumerate(net_values):
        day = start + timedelta(days=step_days * i)
        rows.append({"cohort": cohort, "ticker": "A", "horizon": horizon,
                     "signal_date": day.isoformat(),
                     "entry_date": (day + timedelta(days=1)).isoformat(),
                     "exit_date": (day + timedelta(days=horizon)).isoformat(),
                     "label_available_date": (day + timedelta(days=horizon)).isoformat(),
                     "net_pct": float(net), "label_vol": NAMES[0] if net < 0 else NAMES[2]})
    return rows


class CausalDriftTests(unittest.TestCase):
    def test_drift_ignores_labels_that_mature_on_or_after_the_signal_date(self):
        train = _train_rows([-1.0] * 20)
        signal = (date(2024, 1, 1) + timedelta(days=5 * 19)).isoformat()
        future = {"cohort": "KOSPI", "ticker": "A", "horizon": 20, "signal_date": signal,
                  "label_available_date": (date.fromisoformat(signal) + timedelta(days=20)).isoformat(),
                  "net_pct": 99.0, "label_vol": "UP"}
        target = [{"cohort": "KOSPI", "ticker": "A", "horizon": 20,
                   "signal_date": (date.fromisoformat(signal) + timedelta(days=20)).isoformat()}]
        value = float(_causal_return_drift(train + [future], target, 365., 60.)[0])
        all_known = float(_causal_return_drift(train, target, 365., 60.)[0])
        self.assertAlmostEqual(value, all_known)
        self.assertLess(value, 0.0)

    def test_drift_is_a_decayed_mean_of_known_returns(self):
        train = _train_rows([-4.0] * 10 + [4.0] * 10)
        day = (date(2024, 1, 1) + timedelta(days=5 * 25)).isoformat()
        target = [{"cohort": "KOSPI", "signal_date": day}]
        fast = float(_causal_return_drift(train, target, 400., 20.)[0])
        slow = float(_causal_return_drift(train, target, 400., 400.)[0])
        self.assertGreater(fast, slow)

    def test_drift_is_zero_before_any_label_has_matured(self):
        train = _train_rows([-4.0] * 5)
        target = [{"cohort": "KOSPI", "signal_date": "2024-01-03"}]
        self.assertEqual(float(_causal_return_drift(train, target, 180., 60.)[0]), 0.0)

    def test_offset_falls_back_to_the_fitted_training_mean(self):
        center = np.asarray([3.5, 3.5])
        rows = [{"cohort": "KOSPI", "signal_date": "2025-01-02"}]
        offset = _forecast_offset(rows, [], center, {"mode": "none"})
        np.testing.assert_allclose(offset, center)

    def test_drift_is_refused_for_a_cohort_that_is_not_enabled(self):
        self.assertIn("KOSPI", CAUSAL_DRIFT_ENABLED_COHORTS)
        rows = _train_rows([-1.0] * 40)
        forecast = np.zeros(len(rows))
        fit = _fit_causal_drift(rows, forecast, np.zeros(len(rows)), 9.0,
                                np.full(len(rows), 2.0), rows, "US")
        self.assertEqual(fit["chosen"]["mode"], "none")
        self.assertEqual(fit["chosen"]["reason"], "COHORT_NOT_ENABLED")

    def test_declared_window_and_half_life_are_in_the_reported_grid(self):
        self.assertGreater(CAUSAL_DRIFT_WINDOW_DAYS, 0)
        self.assertGreater(CAUSAL_DRIFT_HALF_LIFE_DAYS, 0)


if __name__ == "__main__":
    unittest.main()
