"""KOSPI 200+/250 elite-filter expansion audit (research only).

Answers one question with the shipped code path: if the elite x three-way
UP-gate rule is applied to a wider KOSPI market-cap ranking (top-200, top-250)
instead of the top-100, how many signals appear and does the development /
validation win rate stay where the top-100 table reports it?

Everything here is a research measurement. No threshold is changed, no live
approval is implied, and the shipped 9-column table, 4-stage badge and B+D+E
ladder are untouched.

Usage:
    python kospi_expansion_audit.py --limits 100 200 250
    python kospi_expansion_audit.py --limits 250 --out data/kospi-expansion-latest.json

Data: free Naver OHLCV + Naver investor-flow API + the cached DART disclosure
cache, exactly like ``audit_63_fast.py``. The wider ranking needs its own flow
and disclosure warmup first (``flow_warmup.py`` / ``disclosure_warmup.py`` with
the same ranking), otherwise the D gate rejects the names it has no cache for
and that is reported as coverage, not silently dropped.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from disclosures import DEFAULT_CACHE as DISCLOSURE_CACHE
from elite_filter_audit import (SAMPLE_START, _cohort_report, _period, _resolve_non_overlapping,
                                _stage_metrics, build_rows, elite_universe, stage_accepts,
                                ELITE_VARIANTS)
from elite_up_gate import build_gate_predictions
from market_context import _macro_feature_row, _macro_indicators
from providers import get_historical_investor_flows, get_historical_prices, get_market_series_bundle

REPORT_STAGES=("ELITE+","ELITE-S","ELITE-S+D","ELITE-S+UP","ELITE-S+UPC","ELITE-S+UP+D","ELITE-W")
FRONTIER_CUTS=(50,100,125,150,175,200,225,250)


def _load_frames(items,progress):
    frames={};errors={}
    for ticker,name,market in items:
        try:
            frame,_=get_historical_prices(ticker,market,start_date=SAMPLE_START,min_bars=250)
            frames[ticker]=frame
        except Exception as exc:
            errors[ticker]=f"{type(exc).__name__}: {str(exc)[:120]}"
        if len(frames)%25==0:
            progress(f"PRICE {len(frames)}/{len(items)} loaded, {len(errors)} failed")
    return frames,errors


def _load_flows(tickers,progress):
    flows={};errors={}
    for ticker in tickers:
        try:
            frame,_=get_historical_investor_flows(ticker,start_date="2015-12-01")
            flows[ticker]=frame
        except Exception as exc:
            errors[ticker]=f"{type(exc).__name__}: {str(exc)[:120]}"
        if len(flows)%25==0:
            progress(f"FLOW {len(flows)}/{len(tickers)} loaded, {len(errors)} failed")
    return flows,errors


def _regime_by_date(frames,macro,cohort):
    indicators=_macro_indicators(macro)
    days=sorted({str(pd.Timestamp(d).date()) for frame in frames.values() for d in frame.index})
    return {day:_macro_feature_row(pd.Timestamp(day),cohort,macro,indicators)["market_regime"]
            for day in days}


def _rank_frontier(rows,rank_of):
    """Development/validation win rate as the market-cap cut is widened.

    ``rank_of`` is the 1-based position in the current market-cap ranking. The
    ranking is *current*, so this table isolates "how far down the cap list does
    the edge reach", not a point-in-time tradable filter.
    """
    out=[]
    for row in rows:
        row["_cap_rank"]=rank_of.get(row.get("ticker"),max(rank_of.values() or [0])+1)
    for cut in FRONTIER_CUTS:
        chosen=_resolve_non_overlapping([row for row in rows
            if row.get("_cap_rank",10**9)<=cut and stage_accepts(row,"ELITE-S+UPC")])
        entry={"rank_cut":cut}
        for period in ("development","validation"):
            metrics=_stage_metrics(_period(chosen,period))
            entry[period]={"trades":metrics["trades"],"win_rate_pct":metrics["win_rate_pct"],
                           "profit_factor":metrics["profit_factor"]}
        out.append(entry)
    return out


def run(limits,out_path,progress=print):
    report={"created_utc":datetime.now(timezone.utc).isoformat(),
            "kind":"kospi_elite_expansion_research","status":"RESEARCH_ONLY_NOT_LIVE_APPROVED",
            "rule":"shipped elite x direction3 UP-gate rule, universe widened on the KOSPI ranking only",
            "windows":{"development_end":"2025-11-01","validation_end":"2026-04-01"},
            "disclosure_cache":str(DISCLOSURE_CACHE),
            "universes":{}}
    macro,macro_sources=get_market_series_bundle(start_date=SAMPLE_START,
        end_date=str(pd.Timestamp.today().date()))
    base_universe,_=elite_universe(100)
    kospi_items=base_universe["KOSPI"]
    # One price/flow collection pass for the widest ranking; narrower universes
    # are slices of the same panel so the model sees the same history.
    widest,_=elite_universe(max(limits))
    wide_items=widest["KOSPI"]
    progress(f"PRICE_START {len(wide_items)} names for widest universe")
    frames,price_errors=_load_frames(wide_items,progress)
    progress(f"FLOW_START {len(frames)} names")
    flows,flow_errors=_load_flows(sorted(frames),progress)
    names={ticker:name for ticker,name,_ in wide_items}
    regime=_regime_by_date(frames,macro,"KOSPI")
    for limit in sorted(limits):
        tickers=[ticker for ticker,_,_ in wide_items[:limit] if ticker in frames]
        cohort_frames={t:frames[t] for t in tickers}
        cohort_flows={t:flows[t] for t in tickers if t in flows}
        items=[(t,names[t],"KR") for t in tickers]
        progress(f"UNIVERSE {limit}: {len(tickers)}/{limit} frames, {len(cohort_flows)} flow histories")
        rows,loaded,failures=build_rows(items,frames=cohort_frames,variant=None,flows=cohort_flows,
            regime_by_date=regime,workers=4)
        gate=build_gate_predictions({"KOSPI":cohort_frames},macro,cohort_flows,cohorts=("KOSPI",))
        predictions=gate["predictions"]
        from elite_up_gate import attach_to_rows
        rows=attach_to_rows(rows,predictions,"KOSPI")
        stage_report=_cohort_report(rows)
        coverage={"requested":limit,"loaded":len(loaded),"price_failures":len(price_errors),
                  "flow_histories":len(cohort_flows),"rows":len(rows),
                  "rows_with_flow":sum(1 for row in rows if row.get("flow_data_available")==1.0),
                  "rows_with_disclosure":sum(1 for row in rows
                      if np.isfinite(row.get("disclosure_bad_60d",np.nan)))}
        entry={"coverage":coverage,"stages":{},
               "gate":gate["report"]["cohorts"].get("KOSPI",{}),
               "frontier":_rank_frontier(rows,{t:i+1 for i,(t,_,_) in enumerate(wide_items)})}
        for label in REPORT_STAGES:
            block=stage_report["stages"].get(label)
            if not block:
                continue
            entry["stages"][label]={period:block["periods"][period]
                for period in ("development","validation","diagnostic")}
        report["universes"][str(limit)]=entry
        progress(f"UNIVERSE {limit} done: S+UPC development "
                 f"{entry['stages'].get('ELITE-S+UPC',{}).get('development',{}).get('win_rate_pct')}%")
    report["macro_sources"]=macro_sources
    Path(out_path).write_text(json.dumps(report,ensure_ascii=False,indent=2,default=str),encoding="utf-8")
    progress(f"WROTE {out_path}")
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limits",type=int,nargs="+",default=[100,200,250])
    parser.add_argument("--out",default="data/kospi-expansion-latest.json")
    args=parser.parse_args(argv)
    run(args.limits,args.out)


if __name__=="__main__":
    main()
