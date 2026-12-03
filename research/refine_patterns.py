"""Second-round refinement: sharpen the three new pattern families on the
development window only, then report validation/diagnostic honestly.

Round 1 (kospi_new_patterns.py) fixed eleven variants in advance and every one
landed at 43-50% development win rate. This round asks a different question:
is there a *conditional* subset of those same families that reaches 60-70%,
and what does the execution geometry itself permit? It also checks whether any
of them works as a defensive (RISK_OFF) pattern.

Variants here are defined after seeing development-window evidence, so their
validation/diagnostic numbers are reported as diagnostics, not as independent
confirmation.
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

from audit_300 import metrics, simulate_exit
from disclosures import disclosure_features_for_signal, get_cached_company_disclosures
from trade_execution import entry_quality
from kospi_new_patterns import (HOLD, COST_PCT, LOOKBACK, STOP_ATR, SAMPLE_START,
                                build_features, period, resolve_non_overlapping,
                                elite_flags_for, flow_features, pattern_series)

PANEL = ROOT / "research" / "panel.pkl"
DISCLOSURE_CACHE = Path("/workspace/k200/.cache/stock-radar/disclosures")
D_PARAMS = {"bad_max": 0, "periodic_floor": 20}


def trades_for_mask(f, mask, ticker, rr=2.0, stop_atr=STOP_ATR, hold=HOLD, target_mode="rr"):
    out = []
    n = len(f)
    for i in np.flatnonzero(mask.values):
        if i < LOOKBACK or i + 1 + hold >= n:
            continue
        r = f.iloc[i]
        close = float(r.Close)
        op = float(f.Open.iloc[i + 1])
        atr = float(r.ATR)
        if not (np.isfinite(close) and np.isfinite(op) and np.isfinite(atr) and close > 0 and op > 0 and atr > 0):
            continue
        stop = max(close * 0.905, close - stop_atr * atr)
        stop = min(stop, close * 0.98)
        if target_mode == "mean":
            take = float(r.BBMID) if np.isfinite(r.BBMID) else close + rr * (close - stop)
        else:
            take = close + rr * (close - stop)
        check = entry_quality(op, stop, take, reference=close, cost_pct=COST_PCT)
        if not check["accepted"]:
            continue
        outcome = simulate_exit(f, i, op, stop, take, max_days=hold, cost_pct=COST_PCT)
        if not outcome:
            continue
        out.append({
            "ticker": ticker, "signal_date": str(pd.Timestamp(f.index[i]).date()),
            "entry_date": str(pd.Timestamp(f.index[i + 1]).date()),
            "exit_date": str(pd.Timestamp(f.index[outcome["exit_index"]]).date()),
            "net_pct": outcome["net_pct"], "exit_reason": outcome["exit_reason"],
            "entry_net_rr": check["net_rr"], "signal_rsi": float(r.RSI),
            "dd60": float(r.dd60), "vol_ratio": float(r.vol_ratio),
            "flow_inst5": float(r.flow_inst5), "flow_foreign5": float(r.flow_foreign5),
            "regime": None,
        })
    return out


def refined_series(f: pd.DataFrame) -> dict[str, pd.Series]:
    trend = (f.Close > f.MA200) & (f.MA60 > f.MA200) & f.MA200_UP20
    both_up = (f.flow_inst5 > 0) & (f.flow_foreign5 > 0)
    base = f[["Close", "Open", "ATR", "VOL20", "RSI"]].notna().all(axis=1)
    up = f.up_day
    p = {}
    # conviction pullback: deeper volume confirmation + both investor groups
    p["P1_conviction"] = (trend & base & f.dd60.between(-15, -5) & f.RSI.between(35, 50) &
                          up & (f.vol_ratio >= 1.5) & both_up)
    # reclaim of the 20-day line out of a shallow dip, in an uptrend
    p["P1_reclaim_ma20"] = (trend & base & (f.Close > f.MA20) & (f.Close.shift(1) <= f.MA20.shift(1)) &
                            f.dd60.between(-10, -3) & f.RSI.between(40, 55) & (f.vol_ratio >= 1.2))
    # capitulation reversal: heavy volume, RSI very low, both groups buying
    p["P2_capitulation"] = (base & (f.RSI <= 30) & (f.bb_pos <= 1.0) & (f.vol_ratio >= 1.8) &
                            both_up & up)
    # hammer reclaim of the lower band
    p["P2_hammer"] = (base & (f.RSI <= 35) & (f.Low < f.BBLOW) & (f.Close > f.BBLOW) & (f.vol_ratio >= 1.5))
    # accumulation right under the 20-day high, both groups buying, volume expanding
    p["P3_breakout_prep"] = (base & (f.Close > f.MA60) & (f.MA60 > f.MA200) & f.ret20.abs().le(8) &
                             (f.dd60 >= -4) & both_up & (f.flow_inst_days5 >= 3) & (f.vol_ratio >= 1.5) & up)
    # fresh net-buy transition (the brief's "순매수 전환")
    inst_switch = (f.flow_inst5 > 0) & (f.flow_inst5_prev5 <= 0)
    both_switch = inst_switch & (f.flow_foreign5 > 0)
    p["P1_transition"] = (trend & base & f.dd60.between(-15, -5) & f.RSI.between(35, 50) &
                          up & (f.vol_ratio >= 1.0) & (inst_switch | both_switch))
    p["P2_transition"] = (base & (f.RSI <= 32) & (f.bb_pos <= 1.03) & up & (f.vol_ratio >= 1.2) &
                          (inst_switch | both_switch))
    return {k: v.fillna(False).astype(bool) for k, v in p.items()}


def defensive_series(f):
    """Breakout-independent bounce rules that would be allowed in RISK_OFF."""
    base = f[["Close", "Open", "ATR", "VOL20", "RSI"]].notna().all(axis=1)
    both_up = (f.flow_inst5 > 0) & (f.flow_foreign5 > 0)
    return {
        "DEF_pullback_flow": (base & (f.Close > f.MA200) & f.dd60.between(-15, -5) &
                              f.RSI.between(35, 50) & f.up_day & (f.vol_ratio >= 1.0) & both_up),
        "DEF_oversold_bigvol": (base & (f.RSI <= 32) & (f.bb_pos <= 1.03) & (f.vol_ratio >= 1.8) &
                                f.up_day & both_up),
    }


def summarize(trades, disclosure=None):
    out = {"all": metrics(trades), "periods": {}}
    for ph in ("development", "validation", "diagnostic"):
        out["periods"][ph] = metrics(period(trades, ph))
    reasons = {}
    for t in trades:
        r = t.get("exit_reason", "?")
        reasons.setdefault(r, {"trades": 0, "wins": 0})
        reasons[r]["trades"] += 1
        reasons[r]["wins"] += int(t["net_pct"] > 0)
    out["exit_reasons"] = {k: {"trades": v["trades"], "win_rate_pct": round(100 * v["wins"] / v["trades"], 1)}
                           for k, v in reasons.items()}
    return out


def main():
    panel = pickle.load(open(PANEL, "rb"))
    frames, flows = panel["frames"], panel["flows"]
    regime = panel["regime"]
    names = {c: n for c, n, _ in panel["items"]}
    feats = {c: build_features(frames[c], flows.get(c)) for c in frames}
    masks = {c: refined_series(feats[c]) for c in frames}
    def_masks = {c: defensive_series(feats[c]) for c in frames}

    # disclosure cache with full 2015- coverage where available
    disclosures = {}
    for code, name in names.items():
        rec = get_cached_company_disclosures(code, name, start_date="2015-12-01", end_date="2026-11-13",
                                             cache_dir=DISCLOSURE_CACHE,
                                             first_trading_date=str(pd.Timestamp(frames[code].index[0]).date()))
        diag = rec.get("diagnostics", {})
        if diag.get("available") and rec.get("records"):
            disclosures[code] = rec

    def d_pass(t):
        rec = disclosures.get(t["ticker"])
        if not rec:
            return None
        feats_d = disclosure_features_for_signal(rec["records"], t["signal_date"], frames[t["ticker"]].index, available=True)
        bad, per = feats_d.get("disclosure_bad_60d"), feats_d.get("disclosure_periodic_days_since")
        if not (np.isfinite(bad) and np.isfinite(per)):
            return None
        return bool(bad <= D_PARAMS["bad_max"] and per >= D_PARAMS["periodic_floor"])

    report = {"created_utc": pd.Timestamp.utcnow().isoformat(),
              "status": "RESEARCH_ONLY_NOT_LIVE_APPROVED",
              "note": "Variants defined after development-window inspection; validation/diagnostic are diagnostics only.",
              "disclosure_available_n": len(disclosures),
              "patterns": {}}
    for p in list(next(iter(masks.values())).keys()):
        trades = []
        for c, m in masks.items():
            trades.extend(trades_for_mask(feats[c], m[p], c))
        trades = resolve_non_overlapping(trades)
        entry = summarize(trades)
        b = resolve_non_overlapping([t for t in trades if regime.get(t["signal_date"], "UNKNOWN") != "RISK_OFF"])
        entry["b_gated"] = summarize(b)
        dl = [t for t in b if d_pass(t) is True]
        entry["b_d_gated"] = summarize(resolve_non_overlapping(dl))
        entry["d_coverage"] = len(dl)
        report["patterns"][p] = entry

    # defensive rules, measured inside RISK_OFF only
    report["defensive"] = {}
    for p in list(next(iter(def_masks.values())).keys()):
        trades = []
        for c, m in def_masks.items():
            trades.extend(trades_for_mask(feats[c], m[p], c))
        trades = resolve_non_overlapping([t for t in trades if regime.get(t["signal_date"]) == "RISK_OFF"])
        report["defensive"][p] = summarize(trades)

    # geometry sensitivity on the best round-1 family (P2 oversold) and P1
    report["geometry"] = {}
    round1 = {c: pattern_series(feats[c]) for c in frames}
    for p in ("P1_pullback", "P2_oversold"):
        grid = {}
        for rr in (1.0, 1.5, 1.6, 1.8, 2.0, 2.5, 3.0):
            trades = []
            for c, m in round1.items():
                trades.extend(trades_for_mask(feats[c], m[p], c, rr=rr))
            trades = resolve_non_overlapping(trades)
            grid[f"rr{rr}"] = {ph: metrics(period(trades, ph)) for ph in ("development", "validation", "diagnostic")}
        report["geometry"][p] = grid

    out = ROOT / "research" / "refined.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("saved", out)

    for p, e in report["patterns"].items():
        def f(m):
            return f"{m['trades']}/{m['win_rate_pct']}%/{m['mean_net_pct']}%/PF{m['profit_factor']}"
        print(f"{p:20s} all {f(e['all'])} | dev {f(e['periods']['development'])} | val {f(e['periods']['validation'])} | diag {f(e['periods']['diagnostic'])}")
        print(f"{'':20s} B dev {f(e['b_gated']['periods']['development'])} | B+D dev {f(e['b_d_gated']['periods']['development'])} (n_D={e['d_coverage']})")
    for p, e in report["defensive"].items():
        print(p, e["all"])


if __name__ == "__main__":
    main()
