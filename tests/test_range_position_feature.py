"""The 20-day range-position feature: bounds, causal definition, row wiring."""
import unittest

import numpy as np
import pandas as pd

from expanded_direction_audit import (
    CENTERS, FEATURES, SCALES, _features, _make_rows, range_position,
)


def _frame(close):
    close = pd.Series(close, index=pd.bdate_range("2016-01-01", periods=len(close)))
    return pd.DataFrame({
        "Open": close * 0.999, "High": close * 1.01, "Low": close * 0.99,
        "Close": close, "Volume": np.full(len(close), 10000.),
    })


class RangePositionFeatureTest(unittest.TestCase):
    def test_schema_registers_the_feature(self):
        self.assertIn("range_pos_20", FEATURES)
        self.assertEqual(CENTERS["range_pos_20"], 0.5)
        self.assertGreater(SCALES["range_pos_20"], 0)

    def test_feature_is_bounded_and_neutral_on_a_flat_range(self):
        close = pd.Series([100.0] * 30)
        pos = range_position(close)
        self.assertTrue(np.allclose(pos.to_numpy(), 0.5))

    def test_feature_tracks_position_inside_the_trailing_range(self):
        close = pd.Series([100.0] * 20 + [120.0, 110.0])
        pos = range_position(close)
        self.assertAlmostEqual(float(pos.iloc[20]), 1.0)   # new 20-day high
        self.assertAlmostEqual(float(pos.iloc[21]), 0.5)   # midpoint of 100..120
        self.assertTrue(np.all((pos.dropna() >= 0) & (pos.dropna() <= 1)))

    def test_feature_uses_no_future_bar(self):
        base = [100.0 + (i % 7) for i in range(60)]
        changed = list(base)
        changed[-1] = 500.0  # only the last (future at index 58) bar moves
        pos_base = range_position(pd.Series(base, dtype=float))
        pos_changed = range_position(pd.Series(changed, dtype=float))
        self.assertAlmostEqual(float(pos_base.iloc[58]), float(pos_changed.iloc[58]))
        self.assertNotAlmostEqual(float(pos_base.iloc[59]), float(pos_changed.iloc[59]))

    def test_make_rows_writes_a_finite_bounded_value(self):
        dates = pd.bdate_range("2016-01-01", periods=400)
        px = np.linspace(100, 120, len(dates))
        frame = pd.DataFrame({
            "Open": px * 0.999, "High": px * 1.01, "Low": px * 0.99,
            "Close": px, "Volume": np.full(len(px), 10000.),
        }, index=dates)
        rows = _make_rows(frame, "TEST", "KR", "KOSPI")
        self.assertTrue(rows)
        values = [row["range_pos_20"] for row in rows]
        self.assertTrue(all(np.isfinite(v) for v in values))
        self.assertTrue(all(0.0 <= v <= 1.0 for v in values))
        matrix = _features(rows)
        self.assertEqual(matrix.shape, (len(rows), len(FEATURES)))


if __name__ == "__main__":
    unittest.main()
