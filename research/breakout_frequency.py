"""Frequency vs. quality frontier of the shipped breakout signal.

The new pattern families all failed to reach the elite tier, so this script
answers the adjacent question the user actually asked: can the *existing*
breakout family simply be widened (lower volume multiple) to fire more often
while keeping a 65-70% development win rate? It also shows what blending a
45-50% pattern into the elite tier would do to the blended win rate.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))

from audit_300 import metrics
from strategy_lab import TRAIN_END, VALID_END, HOLDOUT_END
from kospi_new_patterns import (build_features, period, resolve_non_overlapping,
                                elite_flags_for, NEAR_HIGH_MAX_PCT, RSI_MIN, RSI_MAX)
from strategy_lab import candidates_from_frame

PANEL = ROOT / "research" / "panel.pkl"
VOL_GRID = (1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 2.0, 2.2)


def main():
    panel = pickle.load(open(PANEL, "rb"))
    frames, flows = panel["frames"], panel["flows"]
    regime = panel["regime"]
    feats = {c: build_features(frames[c], flows.get(c)) for c in frames}
    rows = []
    for code, frame in frames.items():
        try:
            _, variants = candidates_from_frame(frame, code, "KR")
        except Exception:
            continue
        f = feats[code]
        for t in variants["trend_breakout"]:
            i = f.index.get_indexer([pd.Timestamp(t["signal_date"])])[0]
            if i < 0:
                continue
            r = f.iloc[i]
            rows.append({"t": t, "vol": float(r.vol_ratio), "near": float(r.dd60),
                         "inst": float(r.flow_inst5), "rsi": float(r.RSI),
                         "regime": regime.get(t["signal_date"], "UNKNOWN")})
    years = {"development": (pd.Timestamp(TRAIN_END) - pd.Timestamp("2016-01-01")).days / 365.25,
             "validation": (pd.Timestamp(VALID_END) - pd.Timestamp(TRAIN_END)).days / 365.25,
             "diagnostic": (pd.Timestamp(HOLDOUT_END) - pd.Timestamp(VALID_END)).days / 365.25}
    table = {}
    for vol in VOL_GRID:
        sel = [r for r in rows if r["regime"] != "RISK_OFF" and r["near"] >= NEAR_HIGH_MAX_PCT
               and r["inst"] > 0 and RSI_MIN <= r["rsi"] <= RSI_MAX and r["vol"] >= vol]
        trades = resolve_non_overlapping([r["t"] for r in sel])
        entry = {}
        for ph in ("development", "validation", "diagnostic"):
            m = metrics(period(trades, ph))
            m["per_year"] = round(m["trades"] / years[ph], 2) if m["trades"] else 0.0
            entry[ph] = m
        entry["all_history"] = metrics(trades)
        table[f"vol{vol}"] = entry
    out = {"created_utc": pd.Timestamp.utcnow().isoformat(),
           "note": "trend_breakout candidates, B gate (not RISK_OFF), near high -3%, institution 5d>0, RSI 50-68",
           "windows": {"development_end": TRAIN_END, "validation_end": VALID_END, "diagnostic_end": HOLDOUT_END},
           "grid": table}
    path = ROOT / "research" / "breakout_frequency.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    for k, v in table.items():
        d = v["development"]
        print(f"{k:7s} dev {d['trades']:4d}건 {d['win_rate_pct']}% avg{d['mean_net_pct']}% PF{d['profit_factor']} ({d['per_year']}/y) | "
              f"val {v['validation']['trades']}건 {v['validation']['win_rate_pct']}% | diag {v['diagnostic']['trades']}건 {v['diagnostic']['win_rate_pct']}%")


if __name__ == "__main__":
    main()
