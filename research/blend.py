"""Blended frequency/quality if a new pattern is added to the shipped elite tier."""
import json, os, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "research"))
from audit_300 import metrics
from disclosures import disclosure_features_for_signal, get_cached_company_disclosures
from strategy_lab import candidates_from_frame, TRAIN_END, VALID_END, HOLDOUT_END
from kospi_new_patterns import (build_features, period, resolve_non_overlapping, elite_flags_for,
                                pattern_series, trades_for_mask)

panel = pickle.load(open(ROOT / "research/panel.pkl", "rb"))
frames, flows, regime = panel["frames"], panel["flows"], panel["regime"]
names = {c: n for c, n, _ in panel["items"]}
feats = {c: build_features(frames[c], flows.get(c)) for c in frames}
cache = os.environ.get("STOCK_RADAR_DISCLOSURE_CACHE")
disclosures = {}
for code, name in names.items():
    rec = get_cached_company_disclosures(code, name, start_date="2015-12-01", end_date="2026-11-13",
                                         cache_dir=cache,
                                         first_trading_date=str(pd.Timestamp(frames[code].index[0]).date()))
    diag = rec.get("diagnostics", {})
    if diag.get("available") and rec.get("records"):
        disclosures[code] = rec


def d_pass(t):
    rec = disclosures.get(t["ticker"])
    if not rec:
        return False
    fd = disclosure_features_for_signal(rec["records"], t["signal_date"], frames[t["ticker"]].index, available=True)
    bad, per = fd.get("disclosure_bad_60d"), fd.get("disclosure_periodic_days_since")
    if not (np.isfinite(bad) and np.isfinite(per)):
        return False
    return bad <= 0 and per >= 20


elite, p3b, p3b_raw = [], [], []
for code, frame in frames.items():
    _, variants = candidates_from_frame(frame, code, "KR")
    f = feats[code]
    core, strict, plus = elite_flags_for(f)
    for t in variants["trend_breakout"]:
        i = f.index.get_indexer([pd.Timestamp(t["signal_date"])])[0]
        if i >= 0 and plus.iloc[i] and regime.get(t["signal_date"], "UNKNOWN") != "RISK_OFF":
            elite.append({**t, "src": "ELITE+"})
    for t in trades_for_mask(f, pattern_series(f)["P3_accumulation"], code):
        if regime.get(t["signal_date"], "UNKNOWN") != "RISK_OFF":
            p3b_raw.append({**t, "src": "P3"})
p3b = resolve_non_overlapping(p3b_raw)
p3bd = resolve_non_overlapping([t for t in p3b_raw if d_pass(t)])
years = {"development": (pd.Timestamp(TRAIN_END) - pd.Timestamp("2016-01-01")).days/365.25,
         "validation": (pd.Timestamp(VALID_END) - pd.Timestamp(TRAIN_END)).days/365.25,
         "diagnostic": (pd.Timestamp(HOLDOUT_END) - pd.Timestamp(VALID_END)).days/365.25}
out = {"disclosure_tickers": len(disclosures)}
for name, group in (("elite", elite), ("p3_b", p3b), ("p3_bd", p3bd),
                    ("union_b", elite + p3b), ("union_bd", elite + p3bd)):
    trades = resolve_non_overlapping(group)
    out[name] = {}
    for ph in years:
        m = metrics(period(trades, ph)); m["per_year"] = round(m["trades"]/years[ph], 2)
        out[name][ph] = m
print(json.dumps(out, ensure_ascii=False, indent=1))
Path(ROOT / "research/blend.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
