"""Down (하락) timing study for the direction3 audit — research only.

The direction3 audit predicts each stock's 20-day band class; the 2026
diagnostic window is DOWN-heavy (41.6% of rows) while the model names DOWN for
none of them. This module measures whether any *causal* market-state feature
carries DOWN timing information in the development window, so a rule could be
fitted there and carried out of sample.

Nothing here changes a decision. Every function takes the audit's own row
dictionaries (as produced by ``_make_rows`` / ``_attach_context_features``) and
reads the signal-day feature values, the label, and the label's maturity date,
so the study cannot see a label that was not observable at the signal date.

A feature is "usable" only if it ranks DOWN-heavy rows in development, in the
same direction year after year, and keeps that direction out of sample. The
study reports all three, because a feature that only separates the holdout is
not fitted evidence.
"""
from __future__ import annotations

from collections import defaultdict

PERIODS = {"development": ("2016-01-01", "2025-11-01"),
           "validation": ("2025-11-01", "2026-04-01"),
           "diagnostic": ("2026-04-01", "2026-11-01")}
NAMES = ("DOWN", "SIDEWAYS", "UP")

# Market-state features computed from the cohort index, the cross-section and
# the macro bundle; all are known at the signal close (see market_context.py).
MARKET_FEATURES = ("market_index_ma200_gap_pct", "market_index_ma20_gap_pct",
                   "market_index_ma60_gap_pct", "market_index_return_5d_pct",
                   "market_index_return_20d_pct", "market_index_return_60d_pct",
                   "market_index_volatility_20d_pct", "market_volatility_ratio",
                   "market_drawdown_120_pct", "market_risk_off", "market_risk_on",
                   "vix_level", "vix_change_5d_pct", "vix_expanding_percentile",
                   "usdkrw_change_20d_pct", "sp500_return_20d_pct", "sox_return_20d_pct")
INSTRUMENT_FEATURES = ("ret5", "ret20", "ret60", "ret120", "atr_pct", "vol20_pct", "rsi",
                       "ma20_gap", "ma60_gap", "ma200_gap", "turnover_ratio", "volume_flow5",
                       "gap_pct", "intraday_strength20", "xs_ret20", "xs_ret60",
                       "xs_volatility20", "xs_turnover20",
                       "excess_return_20d_pct", "excess_return_60d_pct", "excess_return_120d_pct",
                       "foreign_flow_5d_to_turnover", "foreign_flow_20d_to_turnover",
                       "institution_flow_5d_to_turnover", "institution_flow_20d_to_turnover")
STUDY_FEATURES = MARKET_FEATURES + INSTRUMENT_FEATURES


def period_rows(rows, horizon, period):
    """Rows of one audit period whose label was already observable inside it.

    The audit scores a period on rows whose entry date falls inside it and whose
    label matured before its end; using the same rule here keeps the study's
    sample identical to the scorecard's, so a feature cannot look good on rows
    the audit never scores.
    """
    lo, hi = PERIODS[period]
    return [r for r in rows
            if r.get("horizon") == horizon and lo <= r.get("entry_date", "") < hi
            and r.get("label_available_date", "") < hi and r.get("label_vol") in NAMES]


def rank_auc(values, positive):
    """Area under the ROC curve by rank (Mann-Whitney), None when undefined.

    Implemented directly so the study has no dependency on scikit-learn and the
    number is reproducible in a test without the audit's data.
    """
    pairs = [(float(v), bool(p)) for v, p in zip(values, positive)
             if v is not None and _isfinite(float(v))]
    n_pos = sum(1 for _, p in pairs if p)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    ordered = sorted(enumerate(pairs), key=lambda t: t[1][0])
    ranks = [0.0] * len(ordered)
    i = 0
    while i < len(ordered):
        j = i
        while j + 1 < len(ordered) and ordered[j + 1][1][0] == ordered[i][1][0]:
            j += 1
        average = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[ordered[k][0]] = average
        i = j + 1
    rank_sum = sum(ranks[i] for i in range(len(pairs)) if pairs[i][1])
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _isfinite(value):
    return value == value and value not in (float("inf"), float("-inf"))


def feature_auc(rows, feature):
    """AUC of a feature for DOWN-versus-rest on these rows."""
    values = [r.get(feature) for r in rows]
    positive = [r.get("label_vol") == "DOWN" for r in rows]
    return rank_auc(values, positive)


def down_share_by_quintile(rows, feature, bins=5):
    """DOWN share per equal-count bucket of a feature, with the bucket edges."""
    pairs = [(float(r.get(feature)), r.get("label_vol")) for r in rows
             if r.get(feature) is not None and _isfinite(float(r.get(feature)))]
    if len(pairs) < bins * 10:
        return []
    pairs.sort(key=lambda t: t[0])
    edges = [i * len(pairs) // bins for i in range(bins + 1)]
    table = []
    for a, b in zip(edges[:-1], edges[1:]):
        chunk = pairs[a:b]
        if not chunk:
            continue
        table.append({"n": len(chunk), "low": chunk[0][0], "high": chunk[-1][0],
                      "down_share_pct": 100.0 * sum(1 for _, label in chunk if label == "DOWN") / len(chunk)})
    return table


def yearly_auc(rows, feature, min_rows=60):
    """AUC inside each calendar year of the development window."""
    by_year = defaultdict(list)
    for row in rows:
        by_year[str(row.get("signal_date", ""))[:4]].append(row)
    out = {}
    for year in sorted(by_year):
        chunk = by_year[year]
        if len(chunk) < min_rows:
            continue
        auc = feature_auc(chunk, feature)
        if auc is not None:
            out[year] = auc
    return out


def study(rows, horizon=20, features=STUDY_FEATURES):
    """Full report: per-period AUC, quintile shape and yearly stability."""
    report = {"horizon": horizon, "periods": {}, "features": {}}
    samples = {period: period_rows(rows, horizon, period) for period in PERIODS}
    for period, chunk in samples.items():
        report["periods"][period] = {
            "n": len(chunk),
            "class_share_pct": {name: 100.0 * sum(1 for r in chunk if r.get("label_vol") == name) / len(chunk)
                                if chunk else None for name in NAMES}}
    dev = samples["development"]
    for feature in features:
        dev_auc = feature_auc(dev, feature)
        if dev_auc is None:
            continue
        entry = {"development_auc": dev_auc,
                 "validation_auc": feature_auc(samples["validation"], feature),
                 "diagnostic_auc": feature_auc(samples["diagnostic"], feature),
                 "yearly_development_auc": yearly_auc(dev, feature),
                 "development_quintiles": down_share_by_quintile(dev, feature)}
        entry["yearly_sign_stability"] = _sign_stability(entry["yearly_development_auc"], dev_auc)
        entry["sign_flips_out_of_sample"] = (
            entry["diagnostic_auc"] is not None
            and (dev_auc - 0.5) * (entry["diagnostic_auc"] - 0.5) < 0)
        report["features"][feature] = entry
    ranked = sorted(report["features"].items(),
                    key=lambda kv: -abs((kv[1]["development_auc"] or 0.5) - 0.5))
    report["ranking"] = [{"feature": name, "development_auc": value["development_auc"],
                          "diagnostic_auc": value.get("diagnostic_auc"),
                          "yearly_sign_stability": value.get("yearly_sign_stability")}
                         for name, value in ranked]
    report["verdict"] = verdict(report)
    return report


def _sign_stability(yearly, overall):
    """Share of years whose AUC lies on the same side of 0.5 as the overall one."""
    if not yearly:
        return None
    side = (overall or 0.5) > 0.5
    same = sum(1 for auc in yearly.values() if (auc > 0.5) == side)
    return same / len(yearly)


def verdict(report, min_dev_auc=0.55, min_stability=0.7):
    """Split features into DOWN signals and stable inverse (calm-market) ones.

    A DOWN timing signal needs a *positive* development edge (higher feature ->
    more DOWN) that survives the yearly folds and does not flip out of sample.
    A feature whose edge is negative is kept separately: it says the calmer state
    carries fewer DOWN labels, which is the opposite of a timing signal.
    """
    usable, inverse = [], []
    for name, value in report["features"].items():
        dev_auc = value.get("development_auc") or 0.5
        stability = value.get("yearly_sign_stability") or 0.0
        if stability < min_stability or value.get("sign_flips_out_of_sample"):
            continue
        if dev_auc >= min_dev_auc:
            usable.append(name)
        elif dev_auc <= 1.0 - min_dev_auc:
            inverse.append(name)
    return {"usable_features": usable, "stable_inverse_features": inverse,
            "thresholds": {"min_development_auc_for_down_signal": min_dev_auc,
                           "min_yearly_sign_stability": min_stability,
                           "require_same_sign_out_of_sample": True},
            "statement": ("A DOWN signal needs a development AUC of at least "
                          f"{min_dev_auc:.2f} that keeps its direction in at least "
                          f"{int(min_stability * 100)}% of development years and does not flip "
                          "sign out of sample; below that it is only a stable inverse state.")}


if __name__ == "__main__":
    import json
    import pickle
    import sys

    with open(sys.argv[1], "rb") as handle:
        audit_rows = pickle.load(handle)
    print(json.dumps(study(audit_rows), indent=1, ensure_ascii=False))
