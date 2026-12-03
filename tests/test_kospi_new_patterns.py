import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))

import kospi_new_patterns as K
from strategy_lab import TRAIN_END, VALID_END


def frame_from_closes(closes, volumes=None, start="2018-01-01"):
    index = pd.bdate_range(start, periods=len(closes))
    closes = pd.Series(np.asarray(closes, dtype=float), index=index)
    volumes = pd.Series(np.asarray(volumes if volumes is not None else np.full(len(closes), 1000.0), dtype=float),
                        index=index)
    opens = closes.shift(1).fillna(closes.iloc[0])
    return pd.DataFrame({"Open": opens,
                         "High": np.maximum(opens, closes) * 1.01,
                         "Low": np.minimum(opens, closes) * 0.99,
                         "Close": closes,
                         "Volume": volumes}, index=index)


def uptrend_with_pullback():
    """200일 상승추세 → 5일 -1.5%씩 조정(고점 대비 -7%) → 1% 반등 + 거래량 회복."""
    base = np.linspace(100.0, 200.0, 300)
    dip = base[-1] * np.cumprod(np.full(5, 0.985))
    rebound = dip[-1] * np.cumprod(np.array([1.01, 1.01]))
    tail = np.full(15, rebound[-1])
    closes = np.concatenate([base, dip, rebound, tail])
    volumes = np.concatenate([np.full(len(base), 800.0), np.full(len(dip), 700.0),
                              np.full(len(rebound), 2000.0), np.full(len(tail), 900.0)])
    return frame_from_closes(closes, volumes)


def flat_frame(n=300):
    return frame_from_closes(np.full(n, 100.0))


class PatternDefinitionTest(unittest.TestCase):
    def test_pullback_fires_on_uptrend_dip(self):
        frame = uptrend_with_pullback()
        f = K.build_features(frame, None)
        mask = K.pattern_series(f)["P1_pullback"]
        self.assertTrue(mask.any(), "눌림목 규칙이 정상 상승추세 조정에서 신호를 내야 한다")

    def test_pullback_is_silent_without_trend(self):
        frame = flat_frame()
        f = K.build_features(frame, None)
        for name, mask in K.pattern_series(f).items():
            self.assertFalse(mask.any(), f"{name}은(는) 추세 없는 횡보에서 신호를 내면 안 된다")

    def test_flow_features_follow_signed_sums(self):
        index = pd.bdate_range("2018-01-01", periods=300)
        frame = frame_from_closes(np.linspace(100, 120, 300))
        flow = pd.DataFrame({"institution_net_shares": np.full(300, 10.0),
                             "foreign_net_shares": np.full(300, -5.0)}, index=index)
        f = K.build_features(frame, flow)
        self.assertGreater(float(f.flow_inst5.iloc[-1]), 0)
        self.assertLess(float(f.flow_foreign5.iloc[-1]), 0)
        self.assertEqual(float(f.flow_inst_days5.iloc[-1]), 5.0)


class ExecutionGeometryTest(unittest.TestCase):
    def _signal_rows(self, frame):
        f = K.build_features(frame, None)
        mask = K.pattern_series(f)["P1_pullback"]
        return f, mask

    def test_trade_uses_next_open_and_audit_stop(self):
        frame = uptrend_with_pullback()
        f, mask = self._signal_rows(frame)
        trades = K.trades_for_mask(f, mask, "005930")
        self.assertTrue(trades, "게이트를 통과하는 거래가 최소 1건 있어야 한다")
        t = trades[-1]
        i = f.index.get_loc(pd.Timestamp(t["signal_date"]))
        close = float(f.Close.iloc[i])
        atr = float(f.ATR.iloc[i])
        self.assertAlmostEqual(t["entry"], round(float(f.Open.iloc[i + 1]), 3), places=3)
        expected_stop = min(max(close * 0.905, close - K.STOP_ATR * atr), close * 0.98)
        self.assertAlmostEqual(t["stop"], round(expected_stop, 3), places=3)
        self.assertAlmostEqual(t["take"], round(close + K.RR * (close - expected_stop), 3), places=1)

    def test_gap_up_is_rejected(self):
        frame = uptrend_with_pullback()
        f, mask = self._signal_rows(frame)
        gapped = frame.copy()
        for i in np.flatnonzero(mask.values):
            if i + 1 < len(gapped):
                gapped.iloc[i + 1, gapped.columns.get_loc("Open")] = float(frame.Close.iloc[i]) * 1.05
        f2 = K.build_features(gapped, None)
        trades = K.trades_for_mask(f2, mask, "005930")
        self.assertFalse([t for t in trades if t["signal_date"] in
                          {str(pd.Timestamp(d).date()) for d in gapped.index[np.flatnonzero(mask.values) - 1]}])


class WindowAndOverlapTest(unittest.TestCase):
    def test_period_boundaries_follow_the_audit(self):
        trades = [
            {"signal_date": "2025-10-01", "entry_date": "2025-10-02", "exit_date": "2025-10-15"},
            {"signal_date": "2025-10-31", "entry_date": "2025-11-03", "exit_date": "2025-11-14"},
            {"signal_date": "2026-03-30", "entry_date": "2026-04-01", "exit_date": "2026-04-14"},
        ]
        self.assertEqual(len(K.period(trades, "development")), 1)
        self.assertEqual(len(K.period(trades, "validation")), 1)
        self.assertEqual(len(K.period(trades, "diagnostic")), 1)
        self.assertLess(max(t["exit_date"] for t in K.period(trades, "validation")), VALID_END)

    def test_same_ticker_never_stacks(self):
        trades = [
            {"ticker": "A", "entry_date": "2020-01-02", "exit_date": "2020-01-10"},
            {"ticker": "A", "entry_date": "2020-01-08", "exit_date": "2020-01-20"},
            {"ticker": "B", "entry_date": "2020-01-08", "exit_date": "2020-01-20"},
        ]
        kept = K.resolve_non_overlapping(trades)
        self.assertEqual(len(kept), 2)
        self.assertEqual([t["ticker"] for t in kept], ["A", "B"])


if __name__ == "__main__":
    unittest.main()
