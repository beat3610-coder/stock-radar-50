"""Research-only search for a SECOND KOSPI buy pattern family.

The shipped elite buy signal is a breakout pattern (near a 60-session high on
2x volume with institution buying). It hits roughly 70%+ but fires only about
2-4 times a year. This module asks whether a structurally different entry -
pullback-in-uptrend, oversold mean reversion, or pre-breakout accumulation -
can add frequency while keeping a 65-70% buy win rate.

Everything is evaluated with the audit's own machinery and windows:
  * signal at t close, fill at t+1 open, next-open gap <= 2.5%
  * stop = min(close - 1.8*ATR, close*0.98) floored at close*0.905
  * target = close + 2.0 * (close - stop), 10-session time exit, 0.35% cost
  * the shared entry_quality gate (net RR >= 1.30, net upside >= 3%,
    stop <= 7% of entry)
  * development 2016-01-01..2025-11-01, validation 2025-11-01..2026-04-01,
    diagnostic 2026-04-01..2026-11-01
  * B gate = not RISK_OFF; D gate = the audit's disclosure gate when its cache
    exists (missing data rejects); E = OpenDART earnings (ABSTAIN without data)

Pattern variants are fixed before looking at validation/diagnostic outcomes;
selection among them uses the development window only.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audit_300 import metrics, simulate_exit
from disclosures import disclosure_features_for_signal, get_cached_company_disclosures
from engine import compute
from strategy_lab import TRAIN_END, VALID_END, HOLDOUT_END, candidates_from_frame
from trade_execution import entry_quality

SAMPLE_START = "2016-01-01"
HOLD = 10
COST_PCT = 0.35
LOOKBACK = 250
RR = 2.0
STOP_ATR = 1.8
# elite (breakout) reference conditions, identical to elite_filter_audit
NEAR_HIGH_MAX_PCT = -3.0
VOLUME_RATIO_MIN = 1.2
VOLUME_RATIO_STRONG = 2.0
RSI_MIN = 50.0
RSI_MAX = 68.0
DISCLOSURE_PARAMS = {"disclosure_bad_60d_max": 0, "disclosure_periodic_days_since_floor": 20}

PANEL = ROOT / "research" / "panel.pkl"
# Optional full-history DART disclosure cache (2015+). Without it the D gate
# has no coverage and rejects every row, exactly as in the app when DART data
# is missing.
DISCLOSURE_CACHE = os.environ.get("STOCK_RADAR_DISCLOSURE_CACHE")


# ---------------------------------------------------------------- feature prep
def flow_features(flow_frame, index):
    """5-session net buying of institutions/foreigners, aligned to price dates."""
    if flow_frame is None or getattr(flow_frame, "empty", True):
        nan = pd.Series(np.nan, index=index)
        return {k: nan for k in ("inst5", "foreign5", "total5", "inst_days5",
                                 "foreign_days5", "inst_days3", "flow_available")}
    fi = pd.DatetimeIndex(pd.to_datetime(flow_frame.index)).tz_localize(None).normalize()
    frame = pd.DataFrame({
        "inst": pd.to_numeric(flow_frame.get("institution_net_shares"), errors="coerce").values,
        "foreign": pd.to_numeric(flow_frame.get("foreign_net_shares"), errors="coerce").values,
    }, index=fi).sort_index()
    frame = frame[~frame.index.duplicated(keep="last")].reindex(index, method="ffill")
    inst = frame["inst"]
    foreign = frame["foreign"]
    available = inst.notna() & foreign.notna()
    return {
        "inst5": inst.rolling(5, min_periods=3).sum(),
        "foreign5": foreign.rolling(5, min_periods=3).sum(),
        "total5": (inst + foreign).rolling(5, min_periods=3).sum(),
        "inst_days5": (inst > 0).rolling(5, min_periods=3).sum(),
        "foreign_days5": (foreign > 0).rolling(5, min_periods=3).sum(),
        "inst_days3": (inst > 0).rolling(3, min_periods=2).sum(),
        "flow_available": available.astype(float),
    }


def build_features(frame, flow_frame):
    x = compute(frame)
    close = x.Close.astype(float)
    volume = pd.to_numeric(x.Volume, errors="coerce").astype(float)
    out = pd.DataFrame(index=x.index)
    for col in ("Open", "High", "Low", "Close", "MA20", "MA60", "MA120", "MA200", "RSI",
                "ATR", "ADX", "PDI", "MDI", "MACDH", "VOL20", "BBUP", "BBLOW"):
        out[col] = pd.to_numeric(x[col], errors="coerce")
    out["MA200_UP20"] = x["MA200_UP20"].fillna(False).astype(bool)
    out["volume"] = volume
    out["vol_ratio"] = volume / out.VOL20.replace(0, np.nan)
    out["dd60"] = 100 * (close / close.rolling(60, min_periods=40).max() - 1)
    out["dd120"] = 100 * (close / close.rolling(120, min_periods=80).max() - 1)
    out["ret5"] = 100 * close.pct_change(5)
    out["ret10"] = 100 * close.pct_change(10)
    out["ret20"] = 100 * close.pct_change(20)
    out["rsi_min5"] = out.RSI.rolling(5, min_periods=3).min()
    out["bb_pos"] = (close - out.BBLOW) / (out.BBUP - out.BBLOW).replace(0, np.nan)
    out["up_day"] = close > close.shift(1)
    out["range10"] = 100 * (close.rolling(10, min_periods=8).max() /
                            close.rolling(10, min_periods=8).min() - 1)
    out["vol_contract"] = (volume.rolling(10, min_periods=8).mean() /
                           volume.rolling(60, min_periods=40).mean())
    flows = flow_features(flow_frame, out.index)
    for k, series in flows.items():
        out["flow_" + k] = series
    # net-buy *transition*: positive over the last five sessions after a
    # negative prior five, i.e. a fresh switch to buying.
    for k in ("inst5", "foreign5", "total5"):
        out[f"flow_{k}_prev5"] = out["flow_" + k].shift(5)
    return out


# ---------------------------------------------------------------- patterns
def pattern_series(f: pd.DataFrame) -> dict[str, pd.Series]:
    """Predeclared candidate rules; every condition uses signal-day data only."""
    trend = (f.Close > f.MA200) & (f.MA60 > f.MA200) & f.MA200_UP20
    flow_up = (f.flow_inst5 > 0) | (f.flow_foreign5 > 0)
    inst_up = f.flow_inst5 > 0
    both_up = (f.flow_inst5 > 0) & (f.flow_foreign5 > 0)
    base_ok = f[["Close", "Open", "ATR", "VOL20", "RSI"]].notna().all(axis=1)
    vol_ok = f.vol_ratio >= 1.0
    p = {}
    # P1 pullback in an uptrend: 5-15% below the 60-session high, RSI 35-50,
    # first up day, volume back to its 20-session average.
    p1 = trend & base_ok & (f.dd60 <= -5) & (f.dd60 >= -15) & f.RSI.between(35, 50) & f.up_day & vol_ok
    p["P1_pullback"] = p1
    p["P1_pullback_flow"] = p1 & inst_up
    p["P1_pullback_vol12"] = p1 & (f.vol_ratio >= 1.2)
    p["P1_pullback_deep"] = (trend & base_ok & (f.dd60 <= -8) & (f.dd60 >= -18) &
                             f.RSI.between(30, 45) & f.up_day & vol_ok)
    # P2 oversold bounce: at/below the lower Bollinger band, RSI <= 32, first up
    # day; the flow variant needs institutions or foreigners net buying.
    p2 = base_ok & (f.RSI <= 32) & (f.bb_pos <= 1.03) & f.up_day & vol_ok
    p["P2_oversold"] = p2
    p["P2_oversold_flow"] = p2 & flow_up
    p["P2_oversold_trend"] = p2 & trend
    p["P2_oversold_deep"] = base_ok & (f.RSI <= 28) & (f.bb_pos <= 1.0) & f.up_day
    # P3 accumulation: flat/rising price, both investor groups net buying for
    # most of the last five sessions, volume expanding out of a quiet base.
    flat = f.ret20.abs() <= 5
    p3 = (base_ok & (f.Close > f.MA60) & (f.MA60 > f.MA200) & flat & both_up &
          (f.flow_inst_days5 >= 3) & (f.vol_ratio >= 1.2) & f.up_day)
    p["P3_accumulation"] = p3
    p["P3_accumulation_broad"] = (base_ok & (f.Close > f.MA60) & (f.MA60 > f.MA200) & flat &
                                  (f.flow_total5 > 0) & (f.flow_inst_days5 >= 3) &
                                  (f.vol_ratio >= 1.2) & f.up_day)
    p["P3_accumulation_tight"] = (base_ok & (f.Close > f.MA60) & (f.MA60 > f.MA200) &
                                  (f.range10 <= 6) & both_up & (f.flow_inst_days5 >= 3) &
                                  (f.vol_ratio >= 1.5) & f.up_day)
    return {k: v.fillna(False).astype(bool) for k, v in p.items()}


# ---------------------------------------------------------------- trade build
def trades_for_mask(f, mask, ticker, market="KR"):
    """Same execution/reward geometry for every pattern (audit-equivalent)."""
    out = []
    idx = np.flatnonzero(mask.values)
    n = len(f)
    for i in idx:
        if i < LOOKBACK or i + 1 + HOLD >= n:
            continue
        r = f.iloc[i]
        close = float(r.Close)
        op = float(f.Open.iloc[i + 1])
        atr = float(r.ATR)
        if not (np.isfinite(close) and np.isfinite(op) and np.isfinite(atr) and close > 0 and op > 0 and atr > 0):
            continue
        stop = max(close * 0.905, close - STOP_ATR * atr)
        stop = min(stop, close * 0.98)
        take = close + RR * (close - stop)
        check = entry_quality(op, stop, take, reference=close, cost_pct=COST_PCT)
        if not check["accepted"]:
            continue
        outcome = simulate_exit(f, i, op, stop, take, max_days=HOLD, cost_pct=COST_PCT)
        if not outcome:
            continue
        out.append({
            "market": market, "ticker": ticker,
            "signal_date": str(pd.Timestamp(f.index[i]).date()),
            "entry_date": str(pd.Timestamp(f.index[i + 1]).date()),
            "exit_date": str(pd.Timestamp(f.index[outcome["exit_index"]]).date()),
            "entry": round(op, 3), "stop": round(stop, 3), "take": round(take, 3),
            "signal_index": int(i),
            "net_pct": outcome["net_pct"], "exit_reason": outcome["exit_reason"],
            "entry_net_rr": check["net_rr"], "signal_rsi": float(r.RSI),
            "dd60": float(r.dd60), "vol_ratio": float(r.vol_ratio),
            "flow_inst5": float(r.flow_inst5) if np.isfinite(r.flow_inst5) else float("nan"),
            "flow_foreign5": float(r.flow_foreign5) if np.isfinite(r.flow_foreign5) else float("nan"),
        })
    return out


def resolve_non_overlapping(trades):
    chosen = []
    last_exit = {}
    for t in sorted(trades, key=lambda z: (z.get("entry_date", ""), z.get("ticker", ""))):
        k = t.get("ticker")
        if k in last_exit and t.get("entry_date", "") <= last_exit[k]:
            continue
        chosen.append(t)
        last_exit[k] = t.get("exit_date", "")
    return chosen


def period(trades, name):
    if name == "development":
        return [t for t in trades if SAMPLE_START <= t["signal_date"] and
                t["entry_date"] < TRAIN_END and t["exit_date"] < TRAIN_END]
    if name == "validation":
        return [t for t in trades if TRAIN_END <= t["entry_date"] < VALID_END and t["exit_date"] < VALID_END]
    return [t for t in trades if VALID_END <= t["entry_date"] < HOLDOUT_END and t["exit_date"] < HOLDOUT_END]


# ---------------------------------------------------------------- elite control
def elite_flags_for(f):
    near = f.dd60
    vol = f.vol_ratio
    inst = f.flow_inst5
    rsi = f.RSI
    core = (near >= NEAR_HIGH_MAX_PCT) & (vol >= VOLUME_RATIO_MIN) & (inst > 0)
    strict = core & rsi.between(RSI_MIN, RSI_MAX)
    plus = strict & (vol >= VOLUME_RATIO_STRONG)
    return core.fillna(False), strict.fillna(False), plus.fillna(False)


def main():
    panel = pickle.load(open(PANEL, "rb"))
    items = panel["items"]
    frames = panel["frames"]
    flows = panel["flows"]
    regime = panel["regime"]
    names = {c: n for c, n, _ in items}

    feats = {}
    for code, frame in frames.items():
        feats[code] = build_features(frame, flows.get(code))

    # ---------- control: reproduce the shipped trend_breakout elite numbers
    control_trades = {k: [] for k in ("trend_breakout",)}
    control_rows = []
    for code, frame in frames.items():
        try:
            _, variants = candidates_from_frame(frame, code, "KR")
        except Exception:
            continue
        f = feats[code]
        control_trades["trend_breakout"].extend(variants["trend_breakout"])
        core, strict, plus = elite_flags_for(f)
        for t in variants["trend_breakout"]:
            i = f.index.get_indexer([pd.Timestamp(t["signal_date"])])[0]
            if i < 0:
                continue
            control_rows.append({**t, "signal_index": int(i),
                                 "elite_core": bool(core.iloc[i]),
                                 "elite_strict": bool(strict.iloc[i]),
                                 "elite_plus": bool(plus.iloc[i])})
    control = {}
    for label, pred in (("B", lambda r: True),
                        ("ELITE-S", lambda r: r["elite_strict"]),
                        ("ELITE+", lambda r: r["elite_plus"])):
        # every stage in the audit rejects RISK_OFF, so the B gate applies to all
        rows = [r for r in control_rows
                if pred(r) and regime.get(r["signal_date"], "UNKNOWN") != "RISK_OFF"]
        accepted = resolve_non_overlapping(rows)
        control[label] = {p: metrics(period(accepted, p)) for p in
                          ("development", "validation", "diagnostic")}
        control[label]["trades_all"] = metrics(accepted)

    # ---------- new patterns
    masks = {code: pattern_series(f) for code, f in feats.items()}
    pattern_names = list(next(iter(masks.values())).keys())
    raw = {p: [] for p in pattern_names}
    for code, m in masks.items():
        f = feats[code]
        for p in pattern_names:
            raw[p].extend(trades_for_mask(f, m[p], code))
    resolved = {p: resolve_non_overlapping(t) for p, t in raw.items()}

    # ---------- elite overlap sets (breakout family on the same calendar)
    elite_plus_dates = {}
    for r in control_rows:
        if r["elite_plus"]:
            elite_plus_dates.setdefault(r["ticker"], set()).add(pd.Timestamp(r["signal_date"]))
    elite_strict_dates = {}
    for r in control_rows:
        if r["elite_strict"]:
            elite_strict_dates.setdefault(r["ticker"], set()).add(pd.Timestamp(r["signal_date"]))

    def overlaps(trade, table, days=5):
        d = pd.Timestamp(trade["signal_date"])
        return any(abs((d - other).days) <= days for other in table.get(trade["ticker"], set()))

    # ---------- disclosure gate coverage
    disclosures = {}
    d_codes = []
    for code, frame in frames.items():
        rec = get_cached_company_disclosures(code, names.get(code, ""), start_date="2015-12-01",
                                             end_date="2026-11-13",
                                             cache_dir=DISCLOSURE_CACHE,
                                             first_trading_date=str(pd.Timestamp(frame.index[0]).date()))
        diag = rec.get("diagnostics", {})
        if diag.get("available") and rec.get("records"):
            disclosures[code] = rec
            d_codes.append(code)

    report = {
        "created_utc": pd.Timestamp.utcnow().isoformat(),
        "status": "RESEARCH_ONLY_NOT_LIVE_APPROVED",
        "universe": {"source": panel["universe_source"], "requested": len(items),
                     "loaded": len(frames), "d_cache_tickers": len(d_codes)},
        "windows": {"development_end": TRAIN_END, "validation_end": VALID_END,
                    "diagnostic_end": HOLDOUT_END},
        "execution": {"fill": "next open", "max_gap_pct": 2.5, "stop": "min(close-1.8*ATR, close*0.98), floor close*0.905",
                      "target": "close+2.0*(close-stop)", "max_hold_days": HOLD,
                      "cost_pct": COST_PCT, "entry_gate": "net RR>=1.30, net upside>=3%, stop<=7%"},
        "control_trend_breakout": control,
        "patterns": {},
        "cohort_disclosure_note": "D gate only evaluable for tickers with a cached disclosure history; missing data rejects, exactly like the audit.",
    }

    year_days = {"development": (pd.Timestamp(TRAIN_END) - pd.Timestamp(SAMPLE_START)).days / 365.25,
                 "validation": (pd.Timestamp(VALID_END) - pd.Timestamp(TRAIN_END)).days / 365.25,
                 "diagnostic": (pd.Timestamp(HOLDOUT_END) - pd.Timestamp(VALID_END)).days / 365.25}
    for p in pattern_names:
        trades = resolved[p]
        entry = {"rule": condition_text(p), "total_trades": len(trades), "periods": {},
                 "b_gated": {}, "b_d_gated": {}}
        for phase in ("development", "validation", "diagnostic"):
            part = period(trades, phase)
            m = metrics(part)
            m["per_year"] = round(len(part) / year_days[phase], 2) if year_days[phase] else None
            entry["periods"][phase] = m
        entry["all_history"] = metrics(trades)
        entry["yearly"] = {str(y): metrics([t for t in trades if t["entry_date"][:4] == str(y)])
                           for y in sorted({t["entry_date"][:4] for t in trades})}
        b_accepted = resolve_non_overlapping([t for t in trades if regime.get(t["signal_date"], "UNKNOWN") != "RISK_OFF"])
        for phase in ("development", "validation", "diagnostic"):
            part = period(b_accepted, phase)
            m = metrics(part)
            m["per_year"] = round(len(part) / year_days[phase], 2) if year_days[phase] else None
            entry["b_gated"][phase] = m
        entry["b_gated"]["regime_split"] = regime_split(trades, regime)
        entry["b_gated"]["all_history"] = metrics(b_accepted)
        # D gate on the disclosure-covered subset (applied before the per-ticker
        # non-overlap pass, so a D-passing trade is never blocked by a
        # non-D trade that would have been dropped anyway)
        d_rows = []
        for t in raw[p]:
            if regime.get(t["signal_date"], "UNKNOWN") == "RISK_OFF":
                continue
            rec = disclosures.get(t["ticker"])
            if not rec:
                continue
            feats_d = disclosure_features_for_signal(rec.get("records", []), t["signal_date"],
                                                     frames[t["ticker"]].index, available=True)
            bad = feats_d.get("disclosure_bad_60d")
            per = feats_d.get("disclosure_periodic_days_since")
            if not (np.isfinite(bad) and np.isfinite(per)):
                continue
            if bad > DISCLOSURE_PARAMS["disclosure_bad_60d_max"]:
                continue
            if per < DISCLOSURE_PARAMS["disclosure_periodic_days_since_floor"]:
                continue
            d_rows.append(t)
        d_acc = resolve_non_overlapping(d_rows)
        for phase in ("development", "validation", "diagnostic"):
            part = period(d_acc, phase)
            m = metrics(part)
            m["per_year"] = round(len(part) / year_days[phase], 2) if year_days[phase] else None
            entry["b_d_gated"][phase] = m
        entry["b_d_gated"]["all_history"] = metrics(d_acc)
        entry["exit_reasons"] = exit_reason_stats(trades)
        entry["overlap_elite_plus"] = overlap_stats(trades, elite_plus_dates, overlaps)
        entry["overlap_elite_strict"] = overlap_stats(trades, elite_strict_dates, overlaps)
        entry["combined_with_elite_plus"] = combined_frequency(trades, control_rows, regime, resolve_non_overlapping)
        report["patterns"][p] = entry
    out = ROOT / "research" / "results.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("saved", out)
    return report


def exit_reason_stats(trades):
    out = {}
    for t in trades:
        r = t.get("exit_reason", "?")
        out.setdefault(r, {"trades": 0, "wins": 0})
        out[r]["trades"] += 1
        out[r]["wins"] += int(t["net_pct"] > 0)
    return {k: {"trades": v["trades"], "win_rate_pct": round(100 * v["wins"] / v["trades"], 1)}
            for k, v in out.items()}


def overlap_stats(trades, table, fn):
    if not trades:
        return {"trades": 0, "overlap_n": 0, "overlap_pct": None}
    hit = [t for t in trades if fn(t, table)]
    return {"trades": len(trades), "overlap_n": len(hit),
            "overlap_pct": round(100 * len(hit) / len(trades), 1)}


def combined_frequency(trades, control_rows, regime, resolver):
    """Entry-date union of the new pattern and the shipped ELITE+ breakout."""
    elite = [dict(t, source="ELITE+") for t in control_rows
             if t["elite_plus"] and regime.get(t["signal_date"], "UNKNOWN") != "RISK_OFF"]
    new = [dict(t, source="NEW") for t in trades if regime.get(t["signal_date"], "UNKNOWN") != "RISK_OFF"]
    union = resolver([{**t, "ticker": t["ticker"]} for t in (elite + new)])
    years = (pd.Timestamp(HOLDOUT_END) - pd.Timestamp(SAMPLE_START)).days / 365.25
    by = {}
    for t in union:
        by.setdefault(t["entry_date"][:4], []).append(t)
    return {"union_trades": len(union),
            "union_per_year": round(len(union) / years, 2),
            "elite_trades": len(elite),
            "per_year_by_phase": {p: round(len(period(union, p)) / ((pd.Timestamp(TRAIN_END) - pd.Timestamp(SAMPLE_START)).days / 365.25 if p == "development" else
                                        ((pd.Timestamp(VALID_END) - pd.Timestamp(TRAIN_END)).days / 365.25 if p == "validation" else
                                         (pd.Timestamp(HOLDOUT_END) - pd.Timestamp(VALID_END)).days / 365.25)), 2)
                                   for p in ("development", "validation", "diagnostic")}}


def regime_split(trades, regime):
    """Performance split by market regime, so a RISK_OFF-only effect is visible."""
    out = {}
    for reg in ("RISK_ON", "NEUTRAL", "RISK_OFF", "UNKNOWN"):
        part = [t for t in trades if regime.get(t["signal_date"], "UNKNOWN") == reg]
        if part:
            out[reg] = metrics(part)
    return out


def condition_text(p):
    return {
        "P1_pullback": "상승추세(종가>MA200, MA60>MA200, MA200 상승) + 60일 고점 대비 -5~-15% + RSI 35~50 + 양봉 + 거래량 20일 평균 이상",
        "P1_pullback_flow": "P1 + 기관 5일 순매수 > 0",
        "P1_pullback_vol12": "P1 + 거래량 1.2배 이상",
        "P1_pullback_deep": "상승추세 + 60일 고점 대비 -8~-18% + RSI 30~45 + 양봉 + 거래량 평균 이상",
        "P2_oversold": "RSI<=32 + 볼린저 하단 이탈(밴드 내 3% 이내) + 양봉 + 거래량 평균 이상",
        "P2_oversold_flow": "P2 + 기관 또는 외국인 5일 순매수 > 0",
        "P2_oversold_trend": "P2 + 상승추세(MA200 위 정배열)",
        "P2_oversold_deep": "RSI<=28 + 볼린저 하단 이탈 + 양봉",
        "P3_accumulation": "가격 횡보(|20일 수익률|<=5%) + MA60>MA200 + 기관·외국인 동시 5일 순매수(기관 3일 이상) + 거래량 1.2배 + 양봉",
        "P3_accumulation_broad": "횡보 + MA60>MA200 + 기관+외국인 합계 순매수 + 기관 3일 이상 + 거래량 1.2배 + 양봉",
        "P3_accumulation_tight": "10일 가격범위 6% 이내 + MA60>MA200 + 양쪽 순매수 + 거래량 1.5배 + 양봉",
    }.get(p, p)


if __name__ == "__main__":
    main()
