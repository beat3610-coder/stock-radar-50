import unittest

import numpy as np

from expanded_direction_audit import (
    DOWN_TIMING_GATE_ENABLED_COHORTS, DOWN_TIMING_GATE_MAX_DEV_DROP_PP,
    DOWN_TIMING_GATE_MIN_BASE_RATE, DOWN_TIMING_GATE_MIN_HISTORY,
    _apply_down_timing_gate, _causal_class_priors, _decayed_quantile,
    _fit_down_timing_gate, _stance,
)


NAMES = ("DOWN", "SIDEWAYS", "UP")


def _rows(n, start=0, cohort="KOSPI", step_days=5):
    from datetime import date, timedelta
    base = date(2024, 1, 1)
    rows = []
    for i in range(n):
        day = base + timedelta(days=step_days * (i + start))
        rows.append({"cohort": cohort, "signal_date": day.isoformat(),
                     "entry_date": (day + timedelta(days=1)).isoformat(),
                     "label_available_date": (day + timedelta(days=28)).isoformat(),
                     "horizon": 20, "label_vol": NAMES[i % 3]})
    return rows


def _probs(stances):
    """Probability rows with a given UP-minus-DOWN stance and a fixed SIDEWAYS."""
    out = []
    for stance in stances:
        down = 0.30 - stance / 2.0
        up = 0.30 + stance / 2.0
        out.append([down, 0.40, up])
    return np.asarray(out, dtype=float)


class DownTimingGateTests(unittest.TestCase):
    def test_stance_is_up_minus_down(self):
        probs = np.asarray([[0.2, 0.3, 0.5]])
        self.assertAlmostEqual(float(_stance(probs)[0]), 0.3)

    def test_decayed_quantile_follows_recency(self):
        values = np.asarray([-1.0, 0.0, 1.0])
        recent_high = _decayed_quantile(values, np.asarray([100.0, 100.0, 0.0]), .5, 10.)
        flat = _decayed_quantile(values, np.asarray([0.0, 0.0, 0.0]), .5, 10.)
        self.assertGreater(recent_high, flat)

    def test_gate_is_off_for_a_cohort_that_is_not_enabled(self):
        rows = _rows(80, cohort="US")
        probs = _probs(np.linspace(-0.4, 0.1, 80))
        pred = np.full(80, 2, dtype=int)
        prior = np.tile([0.45, 0.30, 0.25], (80, 1))
        out, fired, report = _apply_down_timing_gate(rows, probs, pred, prior, {}, ("KOSPI",))
        self.assertFalse(fired.any())
        self.assertEqual(report["reason"], "COHORT_NOT_ENABLED")
        np.testing.assert_array_equal(out, pred)

    def test_no_firing_below_the_base_rate_floor(self):
        rows = _rows(80)
        probs = _probs(np.linspace(-0.4, 0.1, 80))
        pred = np.full(80, 2, dtype=int)
        low = np.tile([DOWN_TIMING_GATE_MIN_BASE_RATE - 0.02, 0.40, 0.45], (80, 1))
        _, fired, report = _apply_down_timing_gate(rows, probs, pred, low,
                                                   {"mode": "base_rate_rank"}, ("KOSPI",))
        self.assertFalse(fired.any())
        self.assertEqual(report["fired_n"], 0)

    def test_rows_are_decided_down_from_the_bottom_of_the_stance_ranking(self):
        rows = _rows(120)
        # A sawtooth so a row is sometimes at the bottom of its own history.
        stances = -0.15 + 0.25 * np.sin(np.arange(120) / 3.0)
        probs = _probs(stances)
        pred = np.full(120, 2, dtype=int)
        prior = np.tile([0.42, 0.30, 0.28], (120, 1))
        out, fired, report = _apply_down_timing_gate(
            rows, probs, pred, prior,
            {"mode": "base_rate_rank", "min_base_rate": 0.0, "target_share_cap": 0.40,
             "reference_half_life_days": 120.},
            ("KOSPI",))
        self.assertGreater(int(fired.sum()), 0)
        fired_stances = stances[fired]
        kept_stances = stances[~fired]
        self.assertLess(float(fired_stances.mean()), float(kept_stances.mean()))
        np.testing.assert_array_equal(out[fired], np.zeros(int(fired.sum()), dtype=int))
        self.assertLessEqual(report["fired_share_pct"] / 100.0, 0.40 + 1e-9)

    def test_future_rows_cannot_change_an_earlier_decision(self):
        rows = _rows(120)
        stances = np.linspace(-0.30, 0.10, 120)
        prior = np.tile([0.42, 0.30, 0.28], (120, 1))
        pred = np.full(120, 2, dtype=int)
        params = {"mode": "base_rate_rank", "min_base_rate": 0.0, "target_share_cap": 0.40,
                  "reference_half_life_days": 120.}
        _, first, _ = _apply_down_timing_gate(rows, _probs(stances), pred, prior, params, ("KOSPI",))
        # Rewrite everything that happens after row 60: stances, predictions and
        # the base rate. Rows up to 60 must not move.
        moved = _probs(np.concatenate([stances[:61], np.full(59, 0.50)]))
        moved_pred = np.full(120, 2, dtype=int)
        moved_prior = prior.copy()
        moved_prior[61:] = [0.05, 0.05, 0.90]
        _, second, _ = _apply_down_timing_gate(rows, moved, moved_pred, moved_prior, params, ("KOSPI",))
        np.testing.assert_array_equal(first[:61], second[:61])

    def test_causal_prior_ignores_labels_that_have_not_matured(self):
        rows = _rows(60)
        for row in rows:
            row["label_vol"] = "DOWN"
        signal = rows[-1]["signal_date"]
        only_future = [dict(row, label_available_date="2099-01-01",
                            signal_date=signal, horizon=20) for row in rows]
        eval_row = {"signal_date": signal, "horizon": 20}
        prior = _causal_class_priors(only_future, [eval_row], half_life_days=40.)[0]
        np.testing.assert_allclose(prior, np.full(3, 1 / 3.0))

    def test_fit_is_not_adopted_when_development_accuracy_falls_beyond_the_guard(self):
        rows = _rows(200)
        stances = np.linspace(-0.30, 0.10, 200)
        probs = _probs(stances)
        # The ungated decision is already right; the gate would break it.
        pred = np.asarray([NAMES.index(row["label_vol"]) for row in rows], dtype=int)
        prior = np.tile([0.60, 0.20, 0.20], (200, 1))
        result = _fit_down_timing_gate(rows, probs, pred, prior, ("KOSPI",))
        self.assertEqual(result["chosen"]["mode"], "none")
        dropped = [c["accuracy_gain_pp"] for c in result["candidates"]]
        self.assertTrue(all(g >= -DOWN_TIMING_GATE_MAX_DEV_DROP_PP for g in dropped)
                        or result["chosen"]["mode"] == "none")

    def test_fit_adopts_the_gate_when_the_ranking_helps_on_development(self):
        rows = _rows(300)
        stances = -0.15 + 0.25 * np.sin(np.arange(300) / 3.0)
        probs = _probs(stances)
        # The lowest stances are the DOWN rows and the base decision names them UP.
        order = np.argsort(stances)
        for rank, index in enumerate(order):
            rows[index]["label_vol"] = "DOWN" if rank < 120 else "UP"
        pred = np.full(300, 2, dtype=int)
        prior = np.tile([0.40, 0.30, 0.30], (300, 1))
        result = _fit_down_timing_gate(rows, probs, pred, prior, ("KOSPI",))
        self.assertEqual(result["chosen"]["mode"], "base_rate_rank")
        self.assertGreater(result["chosen"]["development_accuracy_gain_pp"], 0)
        gated, fired, _ = _apply_down_timing_gate(rows, probs, pred, prior,
                                                  result["chosen"], ("KOSPI",))
        self.assertGreater(int(fired.sum()), 0)
        self.assertLess(float(np.mean(stances[fired])), float(np.mean(stances[~fired])))

    def test_a_refused_fit_leaves_the_decision_untouched(self):
        rows = _rows(120)
        probs = _probs(-0.15 + 0.25 * np.sin(np.arange(120) / 3.0))
        pred = np.full(120, 2, dtype=int)
        prior = np.tile([0.45, 0.30, 0.25], (120, 1))
        out, fired, report = _apply_down_timing_gate(
            rows, probs, pred, prior,
            {"mode": "none", "reason": "NO_DEVELOPMENT_SUPPORT"}, ("KOSPI",))
        self.assertFalse(fired.any())
        np.testing.assert_array_equal(out, pred)
        self.assertEqual(report["reason"], "NO_DEVELOPMENT_SUPPORT")

    def test_a_selection_pass_cannot_fit_the_gate(self):
        rows = _rows(120)
        probs = _probs(-0.15 + 0.25 * np.sin(np.arange(120) / 3.0))
        pred = np.full(120, 2, dtype=int)
        prior = np.tile([0.45, 0.30, 0.25], (120, 1))
        params = {"target_share_cap": 0.40, "min_base_rate": 0.0,
                  "reference_half_life_days": 120.}
        # A base_rate_rank parameter set is the only one that may act.
        out, fired, _ = _apply_down_timing_gate(rows, probs, pred, prior,
                                                {"mode": "base_rate_rank", **params}, ("KOSPI",))
        self.assertGreater(int(fired.sum()), 0)
        out2, fired2, _ = _apply_down_timing_gate(rows, probs, pred, prior,
                                                  {"mode": "none"}, ("KOSPI",))
        self.assertEqual(int(fired2.sum()), 0)

    def test_min_history_blocks_the_first_rows(self):
        rows = _rows(DOWN_TIMING_GATE_MIN_HISTORY + 5)
        probs = _probs(np.linspace(-0.4, 0.0, DOWN_TIMING_GATE_MIN_HISTORY + 5))
        pred = np.full(len(rows), 2, dtype=int)
        prior = np.tile([0.45, 0.30, 0.25], (len(rows), 1))
        _, fired, _ = _apply_down_timing_gate(rows, probs, pred, prior,
                                              {"mode": "base_rate_rank", "min_base_rate": 0.0},
                                              ("KOSPI",))
        self.assertFalse(fired[:DOWN_TIMING_GATE_MIN_HISTORY].any())

    def test_kospi_is_enabled(self):
        self.assertIn("KOSPI", DOWN_TIMING_GATE_ENABLED_COHORTS)


if __name__ == "__main__":
    unittest.main()
