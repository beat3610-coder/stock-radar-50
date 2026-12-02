"""Research-only elite buy-signal filter on the expanded Korean universe.

The paid-app comparison ("buy win rate 68%") is checked here on the same
signal family the app already ships. Conditions are fixed in advance from
development-window evidence (2016-01-01 .. 2025-11-01); validation and
diagnostic windows are report-only and never select or tune the rule.

Elite means: a B-gated entry (no RISK_OFF) that also sits near a new high on
rising volume while institutions are buying, optionally inside a healthy RSI
band. The module never approves live use and never changes the app's policy
ladder.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from audit_300 import metrics
from disclosures import disclosure_features_for_signal, get_cached_company_disclosures
from naver_api_universe import naver_api_top_market
from opendart import earnings_features_for_signal, earnings_gate_status
from strategy_lab import TRAIN_END, VALID_END, HOLDOUT_END, candidates_from_frame
from market_context import _macro_feature_row, _macro_indicators
from providers import get_historical_prices, get_historical_investor_flows

SAMPLE_START="2016-01-01"
MIN_HISTORY_BARS=250
MAX_GAP_PCT=2.5
NEAR_HIGH_MAX_PCT=-3.0
VOLUME_RATIO_MIN=1.2
RSI_MIN=50.0
RSI_MAX=68.0
VOLUME_RATIO_STRONG=2.0
# The direction3 UP gate and the widened volume cut are separate, predeclared
# research rules. Both were fixed on the development window only: 1.8x volume is
# the widest volume cut that keeps the S shape above 70% development win rate,
# and 0.40 is the model's 20-session +3% UP probability floor.
VOLUME_RATIO_WIDE=1.8
UP_GATE_MIN=0.40
UP_GATE_HORIZON=20
# Two reporting variants of the same gate, both fixed on development only:
# the calibrated probability the app actually shows (compressed scale, so its
# floor sits at 0.36) and the declared 10-session horizon at the same 0.40.
UP_GATE_CAL_MIN=0.36
UP_GATE10_MIN=0.40
UP_GATE_SENSITIVITY=((1.8,0.36),(1.8,0.38),(1.8,0.40),(1.8,0.42),(1.8,0.45),
                     (2.0,0.36),(2.0,0.40),(2.0,0.42))
MIN_STAGE_TRADES=30
ELITE_VARIANTS={"KOSPI":"trend_breakout","KOSDAQ":"trend_pullback_balanced"}
PERIODS=("development","validation","diagnostic")
STAGE_LABELS={
 "A":"legacy_only","B":"legacy_risk_off_hard_gate","B+D":"legacy_risk_off_disclosure",
 "B+D+E":"legacy_risk_off_disclosure_earnings","ELITE":"elite_core","ELITE-S":"elite_strict",
 "ELITE+":"elite_plus","ELITE+D":"elite_core_disclosure","ELITE-S+D":"elite_strict_disclosure",
 "ELITE+D+E":"elite_core_disclosure_earnings","ELITE-W":"elite_wide_volume",
 "ELITE-S+UP":"elite_plus_up_gate","ELITE-S+UPC":"elite_plus_up_gate_calibrated",
 "ELITE-S+UP10":"elite_plus_up_gate_h10",
 "ELITE-S+UP+D":"elite_plus_up_gate_disclosure","ELITE-W+UP":"elite_wide_up_gate",
 "ELITE-W+D":"elite_wide_disclosure","ELITE-W+UP+D":"elite_wide_up_gate_disclosure"}
CONDITION_TEXT={
 "near_high":"종가가 60거래일 최고가 대비 -3% 이내",
 "volume":"거래량이 20거래일 평균의 1.2배 이상",
 "institution_flow":"기관 5거래일 순매수 금액 > 0 (거래대금 대비)",
 "rsi_band":"RSI(14) 50~68 (과열 제외)",
 "volume_strong":"거래량이 20거래일 평균의 2.0배 이상 (S+ 등급)",
 "volume_wide":"거래량이 20거래일 평균의 1.8배 이상 (W 등급, 개발구간에서 고른 넓은 정예)",
 "up_gate":"3방향 밴드모형의 20거래일 UP(+3% 초과) 확률이 0.40 이상 (개발구간에서 확정)",
 "up_gate_calibrated":"화면에 표시되는 보정 UP 확률이 0.36 이상 (같은 게이트의 보정 스케일 판)",
 "up_gate_h10":"3방향 모형의 10거래일(선언 지평) UP 확률이 0.40 이상",
 "b_gate":"시장 국면이 RISK_OFF가 아님",
 "d_gate":"선택된 공시 게이트 통과(나쁜 공시 60일 내 0건, 정기보고 후 최소 경과일)",
 "e_gate":"선택된 실적 게이트에서 REJECT 아님(자료 없으면 ABSTAIN 허용)"}


def elite_universe(kospi_limit=100):
    """Same current-constituent Korean pool the direction3 audit already uses.

    ``kospi_limit`` widens only the KOSPI ranking (research expansion); the
    KOSDAQ leg stays at its shipped top-100 so a wider KOSPI pool cannot change
    the KOSDAQ cohort by accident.
    """
    rows={}
    sources={}
    for market,cohort,limit in (("KR","KOSPI",kospi_limit),("KQ","KOSDAQ",100)):
        items,source=naver_api_top_market(market,limit)
        rows[cohort]=[(code,name,market) for code,name,_ in items]
        sources[cohort]=source
    return rows,sources


def _period(trades,period):
    if period=="development":
        return [t for t in trades if SAMPLE_START<=t["signal_date"] and
                t["entry_date"]<TRAIN_END and t["exit_date"]<TRAIN_END]
    if period=="validation":
        return [t for t in trades if TRAIN_END<=t["entry_date"]<VALID_END and t["exit_date"]<VALID_END]
    return [t for t in trades if VALID_END<=t["entry_date"]<HOLDOUT_END and t["exit_date"]<HOLDOUT_END]


def _resolve_non_overlapping(trades):
    """A ticker never stacks into its own previous position (same rule as the audit)."""
    chosen=[]
    last_exit={}
    for trade in sorted(trades,key=lambda t:(t.get("entry_date",""),t.get("ticker",""))):
        ticker=trade.get("ticker")
        if ticker in last_exit and trade.get("entry_date","")<=last_exit[ticker]:
            continue
        chosen.append(trade)
        last_exit[ticker]=trade.get("exit_date","")
    return chosen


def _stage_metrics(trades):
    result=metrics(trades)
    result["max_drawdown_sequence_pct"]=result.get("max_drawdown_pct")
    result["traded_symbols"]=len({t.get("ticker") for t in trades})
    result["small_sample"]=result["trades"]<MIN_STAGE_TRADES
    return result


def _finite(value):
    try:
        number=float(value)
    except (TypeError,ValueError):
        return float("nan")
    return number if np.isfinite(number) else float("nan")


def flow_features(flow_frame,frame,signal_date):
    """Signal-day flow state from the Naver foreign/institution history."""
    empty={"flow_inst_5d_to_turnover":float("nan"),"flow_foreign_5d_to_turnover":float("nan"),
           "flow_total_5d_to_turnover":float("nan"),"flow_data_available":0.0}
    if flow_frame is None or getattr(flow_frame,"empty",True):
        return empty
    signal=pd.Timestamp(signal_date).normalize()
    index=pd.DatetimeIndex(pd.to_datetime(flow_frame.index)).normalize()
    if signal not in index:
        return empty
    close=pd.to_numeric(frame.Close,errors="coerce").reindex(index)
    volume=pd.to_numeric(frame.get("Volume",pd.Series(0,index=frame.index)),errors="coerce").reindex(index)
    turnover=(close*volume).replace([np.inf,-np.inf],np.nan)
    foreign=pd.to_numeric(flow_frame.get("foreign_net_shares"),errors="coerce")
    institution=pd.to_numeric(flow_frame.get("institution_net_shares"),errors="coerce")
    window=max(1,index.get_loc(signal))
    start=max(0,window-4)
    if window-start+1<3:
        return empty
    turn=float(turnover.iloc[start:window+1].mean())
    if not np.isfinite(turn) or turn<=0:
        return empty
    foreign_sum=float(foreign.iloc[start:window+1].sum())
    inst_sum=float(institution.iloc[start:window+1].sum())
    if not np.isfinite(foreign_sum) or not np.isfinite(inst_sum):
        return empty
    return {"flow_inst_5d_to_turnover":inst_sum/turn,
            "flow_foreign_5d_to_turnover":foreign_sum/turn,
            "flow_total_5d_to_turnover":(inst_sum+foreign_sum)/turn,
            "flow_data_available":1.0}


def _value(row,key):
    try:
        return row[key]
    except (KeyError,IndexError,TypeError):
        return float("nan")


def _price_features(row,frame,signal_date):
    """Signal-close price geometry; nothing from the outcome window is used."""
    index=frame.index.get_indexer([pd.Timestamp(signal_date)],method="pad")[0]
    if index<0:
        return {}
    close=frame.Close.astype(float)
    price=float(close.iloc[index])
    high60=float(close.iloc[max(0,index-60):index+1].max())
    volume=float(pd.to_numeric(frame.Volume,errors="coerce").iloc[index])
    vol20=float(pd.to_numeric(frame.Volume,errors="coerce").iloc[max(0,index-20):index].mean()) if index>0 else float("nan")
    c60=float(close.iloc[max(0,index-60)])
    return {"elite_dist_from_60d_high_pct":100*(price/high60-1) if high60 else float("nan"),
            "elite_volume_ratio":volume/vol20 if vol20 and np.isfinite(vol20) and vol20>0 else float("nan"),
            "elite_return_60d_pct":100*(price/c60-1) if c60 else float("nan"),
            "signal_rsi":_finite(_value(row,"RSI")),
            "signal_adx":_finite(_value(row,"ADX"))}


def elite_flags(row):
    """The predeclared elite conditions, evaluated from signal-day fields only."""
    near=_finite(row.get("elite_dist_from_60d_high_pct"))
    volume=_finite(row.get("elite_volume_ratio"))
    inst=_finite(row.get("flow_inst_5d_to_turnover"))
    rsi=_finite(row.get("signal_rsi"))
    core=bool(np.isfinite(near) and np.isfinite(volume) and np.isfinite(inst) and
        near>=NEAR_HIGH_MAX_PCT and volume>=VOLUME_RATIO_MIN and inst>0)
    strict=bool(core and np.isfinite(rsi) and RSI_MIN<=rsi<=RSI_MAX)
    plus=bool(strict and np.isfinite(volume) and volume>=VOLUME_RATIO_STRONG)
    wide=bool(strict and np.isfinite(volume) and volume>=VOLUME_RATIO_WIDE)
    return {"elite_core":core,"elite_strict":strict,"elite_plus":plus,"elite_wide":wide}


def disclosure_rejects(row,params):
    """Mirror of the audit's selected disclosure gate: missing data rejects."""
    params=params or {}
    bad=_finite(row.get("disclosure_bad_60d"))
    periodic=_finite(row.get("disclosure_periodic_days_since"))
    if not np.isfinite(bad) or not np.isfinite(periodic):
        return True
    if bad>float(params.get("disclosure_bad_60d_max",0)):
        return True
    return bool(periodic<float(params.get("disclosure_periodic_days_since_floor",0)))


def earnings_rejects(row,params):
    params=params or {}
    return earnings_gate_status(row,earnings_momentum_min=params.get("earnings_momentum_min"),
        op_yoy_min=params.get("op_yoy_min"),opm_min=params.get("opm_min"))=="REJECT"


def _finite_between(value,minimum):
    number=_finite(value)
    return bool(np.isfinite(number) and number>=float(minimum))


def up_gate_accepts(row,p_min=UP_GATE_MIN):
    """The direction3 UP gate: a missing or unfitted probability rejects."""
    value=_finite(row.get("up_p_up_raw"))
    return bool(np.isfinite(value) and value>=float(p_min))


def stage_accepts(row,stage,disclosure_params=None,earnings_params=None):
    if stage=="A":
        return True
    if row.get("market_regime")=="RISK_OFF":
        return False
    if stage=="B":
        return True
    disclosure_ok=not disclosure_rejects(row,disclosure_params)
    if stage=="B+D":
        return disclosure_ok
    if stage=="B+D+E":
        return disclosure_ok and not earnings_rejects(row,earnings_params)
    flags=row.get("elite_flags") or elite_flags(row)
    core,strict=flags["elite_core"],flags["elite_strict"]
    plus=bool(flags.get("elite_plus"))
    if stage=="ELITE":
        return core
    if stage=="ELITE-S":
        return strict
    if stage=="ELITE+":
        return plus
    if stage=="ELITE+D":
        return core and disclosure_ok
    if stage=="ELITE-S+D":
        return strict and disclosure_ok
    if stage=="ELITE+D+E":
        return core and disclosure_ok and not earnings_rejects(row,earnings_params)
    if stage=="ELITE-S+UPC":
        return plus and _finite_between(row.get("up_p_up"),UP_GATE_CAL_MIN)
    if stage=="ELITE-S+UP10":
        return plus and _finite_between(row.get("up_p_up_raw_h10"),UP_GATE10_MIN)
    if stage=="ELITE-W":
        return bool(flags.get("elite_wide"))
    if stage=="ELITE-S+UP":
        return plus and up_gate_accepts(row)
    if stage=="ELITE-S+UP+D":
        return plus and up_gate_accepts(row) and disclosure_ok
    if stage=="ELITE-W+UP":
        return bool(flags.get("elite_wide")) and up_gate_accepts(row)
    if stage=="ELITE-W+D":
        return bool(flags.get("elite_wide")) and disclosure_ok
    if stage=="ELITE-W+UP+D":
        return bool(flags.get("elite_wide")) and up_gate_accepts(row) and disclosure_ok
    raise ValueError(f"unknown stage {stage}")


def _load_frame(item,frames):
    ticker,name,market=item
    if frames is not None and ticker in frames:
        return ticker,frames[ticker],frames[ticker].attrs.get("source","provided frames")
    price,source=get_historical_prices(ticker,market,start_date=SAMPLE_START,min_bars=MIN_HISTORY_BARS)
    return ticker,price,source


def load_flows(items,*,workers=12,flows=None):
    """Investor-flow history for the pool; a failure leaves the signal non-elite."""
    if flows is not None:
        return flows,{}
    collected={};failures={}
    def work(item):
        frame,source=get_historical_investor_flows(item[0],start_date="2015-12-01")
        return frame,source
    with ThreadPoolExecutor(max_workers=max(1,workers)) as pool:
        futures={pool.submit(work,item):item for item in items}
        for future in as_completed(futures):
            item=futures[future]
            try:
                frame,source=future.result()
                collected[item[0]]=frame
            except Exception as exc:
                failures[item[0]]=f"{type(exc).__name__}: {str(exc)[:160]}"
    return collected,failures


def build_rows(items,*,frames=None,variant=None,
        flows=None,disclosures=None,earnings=None,regime_by_date=None,workers=6,
        frames_out=None):
    """Build decorated elite rows for one cohort from the same candidate builder."""
    rows=[];failures=[];loaded=[]
    def work(item):
        ticker,frame,source=_load_frame(item,frames)
        if frames_out is not None:
            frames_out[ticker]=frame
        computed,variants=candidates_from_frame(frame,ticker,item[2])
        selected=variants.get(variant,[]) if variant else [t for ts in variants.values() for t in ts]
        return ticker,frame,source,computed,selected,variants
    with ThreadPoolExecutor(max_workers=max(1,workers)) as pool:
        futures={pool.submit(work,item):item for item in items}
        for future in as_completed(futures):
            item=futures[future]
            try:
                ticker,frame,source,computed,trades,variants=future.result()
            except Exception as exc:
                failures.append({"ticker":item[0],"error":f"{type(exc).__name__}: {str(exc)[:200]}"})
                continue
            loaded.append({"ticker":ticker,"name":item[1],"source":source,
                "first_date":str(pd.Timestamp(frame.index[0]).date()),
                "last_date":str(pd.Timestamp(frame.index[-1]).date()),"bars":len(frame),
                "candidate_counts":{name:len(value) for name,value in variants.items()}})
            flow=flows.get(ticker) if flows else None
            if disclosures is not None:
                disclosure=disclosures.get(ticker,{})
            else:
                disclosure=get_cached_company_disclosures(ticker,item[1],start_date="2015-12-01",
                    end_date=_disclosure_end(),first_trading_date=str(pd.Timestamp(frame.index[0]).date()))
            disclosure_diag=disclosure.get("diagnostics",{})
            disclosure_available=bool(disclosure_diag.get("available") and disclosure.get("records"))
            for trade in trades:
                if trade["signal_date"]<SAMPLE_START:
                    continue
                index=frame.index.get_indexer([pd.Timestamp(trade["signal_date"])],method="pad")[0]
                if index<0:
                    continue
                row={**trade}
                row.update(_price_features(computed.iloc[index],frame,trade["signal_date"]))
                row.update(flow_features(flow,frame,trade["signal_date"]))
                row.update(disclosure_features_for_signal(disclosure.get("records",[]),
                    trade["signal_date"],frame.index,available=disclosure_available))
                record=(earnings or {}).get(ticker,{})
                diag=record.get("diagnostics",{})
                row.update(earnings_features_for_signal(record.get("records",[]),trade["signal_date"],
                    corp_code=diag.get("corp_code"),abstain=not bool(diag.get("corp_code"))))
                row["market_regime"]=(regime_by_date or {}).get(trade["signal_date"],"UNKNOWN")
                row["elite_flags"]=elite_flags(row)
                rows.append(row)
    return rows,loaded,failures


def _cohort_params(value,cohort):
    if isinstance(value,dict) and cohort in value:
        return value[cohort]
    return value


def _cohort_report(rows,disclosure_params=None,earnings_params=None):
    report={"stages":{}}
    for label,policy in STAGE_LABELS.items():
        accepted=_resolve_non_overlapping([row for row in rows
            if stage_accepts(row,label,disclosure_params,earnings_params)])
        entry={"stage":policy,"periods":{}}
        for period in PERIODS:
            entry["periods"][period]=_stage_metrics(_period(accepted,period))
        entry["all_history"]=_stage_metrics(accepted)
        report["stages"][label]=entry
    return report


def _yearly(rows):
    years={}
    for row in rows:
        if not row.get("elite_flags",{}).get("elite_core"):
            continue
        years.setdefault(str(row["entry_date"])[:4],[]).append(row)
    return {year:_stage_metrics(value) for year,value in sorted(years.items())}


def _disclosure_end():
    return (date.fromisoformat(HOLDOUT_END)+timedelta(days=12)).isoformat()


def run_elite_filter_audit(*,frames_by_cohort=None,flows=None,disclosures=None,earnings=None,
        disclosure_params=None,earnings_params=None,macro_frames=None,regime_by_date=None,
        workers=6,flow_workers=12,progress=print,kospi_limit=100):
    """Evaluate the predeclared elite filter on the expanded Korean universe.

    ``kospi_limit`` widens the KOSPI ranking only (research expansion). The
    default 100 reproduces the shipped table exactly.
    """
    universe,sources=elite_universe(kospi_limit)
    out={"created_utc":datetime.now(timezone.utc).isoformat(),
        "status":"RESEARCH_ONLY_NOT_LIVE_APPROVED",
        "sample_start":SAMPLE_START,
        "windows":{"development_end":TRAIN_END,"validation_end":VALID_END,"diagnostic_end":HOLDOUT_END},
        "rule":{"universe":f"Naver KOSPI top-{int(kospi_limit)} + KOSDAQ top-100 current constituents (not point-in-time)",
            "signal":"strategy_lab candidate builder, same variant the audit selects per cohort",
            "conditions":CONDITION_TEXT,
            "elite_core":{"near_high_max_pct":NEAR_HIGH_MAX_PCT,"volume_ratio_min":VOLUME_RATIO_MIN,
                "institution_flow_gt":0.0},
            "elite_strict_extra":{"rsi_min":RSI_MIN,"rsi_max":RSI_MAX},
            "elite_plus_extra":{"volume_ratio_min":VOLUME_RATIO_STRONG},
            "elite_wide_extra":{"volume_ratio_min":VOLUME_RATIO_WIDE},
            "up_gate":{"source":"three-way band_regression UP probability, 20 sessions, causal 24-month refits",
                "p_up_min":UP_GATE_MIN,"horizon":UP_GATE_HORIZON,
                "stages":["ELITE-S+UP","ELITE-W+UP","ELITE-W+UP+D"]},
            "selection_basis":"Development window only (2016-01-01..2025-11-01). Validation and diagnostic windows are report-only.",
            "min_stage_trades":MIN_STAGE_TRADES},
        "universe_sources":sources,
        "universe":{},"cohorts":{},
        "honest_limits":[
            "Current constituents create survivorship bias; the pool is not point-in-time.",
            "Conditions were fixed after development-window exploration of a small condition grid; validation is the only honest test and it is thin.",
            "The elite tier is a research hypothesis about the shipped signal family, not proof that a 65-70% buy win rate exists.",
            "Disclosure (D) and earnings (E) gates only have cached coverage for part of the pool; missing data rejects D and abstains on E, which is reported per cohort.",
            "2026 diagnostic history has already been inspected in earlier rounds, so it is a regression diagnostic, not an independent holdout.",
            "The UP gate needs 24 months of matured direction3 labels before its first refit, so it is unavailable for 2016-2017 signals and those rows are rejected by the gate stages.",
            "The UP gate's 0.40 floor and the 1.8x volume cut were both chosen on the development window from a small grid; the volume threshold carries most of the 70% reading and is the change most exposed to grid fitting.",
            "The direction3 model reproduces the audit's development three-way accuracy on this denser panel but not its validation/diagnostic levels (different evaluation rows), so the probabilities here are the same model family, not the identical fitted object."]}
    for cohort,items in universe.items():
        frames=None
        if frames_by_cohort and cohort in frames_by_cohort:
            frames=frames_by_cohort[cohort]
        variant=ELITE_VARIANTS[cohort]
        regime=regime_by_date.get(cohort) if isinstance(regime_by_date,dict) and cohort in (regime_by_date or {}) else None
        if regime is None and macro_frames is not None:
            days=sorted({str(pd.Timestamp(d).date()) for frame in macro_frames.values() for d in frame.index})
            indicators=_macro_indicators(macro_frames)
            regime={day:_macro_feature_row(pd.Timestamp(day),cohort,macro_frames,indicators)["market_regime"]
                for day in days}
        cohort_flows,flow_failures=load_flows(items,workers=flow_workers,flows=flows)
        loaded_frames={}
        rows,loaded,failures=build_rows(items,frames=frames,variant=None,flows=cohort_flows,
            disclosures=disclosures,earnings=earnings,regime_by_date=regime,workers=workers,
            frames_out=loaded_frames)
        gate_block=_apply_up_gate(rows,loaded_frames,cohort_flows,macro_frames,cohort,progress)
        coverage={"loaded":len(loaded),"requested":len(items),"failures":failures,
            "flow_failures_n":len(flow_failures),
            "flow_data_n":sum(1 for row in rows if _finite(row.get("flow_data_available"))==1.0),
            "disclosure_data_n":sum(1 for row in rows if np.isfinite(_finite(row.get("disclosure_bad_60d")))),
            "earnings_data_n":sum(1 for row in rows if _finite(row.get("earnings_data_available"))==1.0),
            "candidate_rows_n":len(rows)}
        dparams=_cohort_params(disclosure_params,cohort)
        eparams=_cohort_params(earnings_params,cohort)
        single=_cohort_report([row for row in rows if row.get("strategy")==variant],dparams,eparams)
        single["variant"]=variant
        single["yearly_elite_core"]=_yearly([row for row in rows if row.get("strategy")==variant])
        single["recent_signal"]=_recent_signal([row for row in rows if row.get("strategy")==variant])
        pooled=_cohort_report(rows,dparams,eparams)
        pooled["variants"]=sorted({row.get("strategy") for row in rows})
        pooled["yearly_elite_core"]=_yearly(rows)
        pooled["yearly_up_gate"]=_yearly_predicate(rows,
            lambda row: (row.get("elite_flags") or {}).get("elite_wide") and up_gate_accepts(row))
        pooled["recent_signal"]=_recent_signal(rows)
        out["cohorts"][cohort]={"single_variant":single,"pooled_family":pooled,
            "coverage":coverage,"candidate_rows_n":len(rows),
            "up_gate":{**gate_block,"threshold_sensitivity":_up_gate_sensitivity(rows)}}
        out["universe"][cohort]={"requested":len(items),"loaded":len(loaded)}
        progress(f"ELITE_AUDIT {cohort} rows={len(rows)} loaded={len(loaded)} failures={len(failures)}")
    return out


def _yearly_predicate(rows,predicate):
    years={}
    for row in rows:
        if not predicate(row):
            continue
        years.setdefault(str(row["entry_date"])[:4],[]).append(row)
    return {year:_stage_metrics(_resolve_non_overlapping(value)) for year,value in sorted(years.items())}


def _apply_up_gate(rows,frames,flow_frames,macro_frames,cohort,progress=print):
    """Attach the direction3 UP probability to elite candidate rows (research only)."""
    block={"status":"NOT_EVALUATED","gate_min":UP_GATE_MIN,"horizon":UP_GATE_HORIZON}
    if not rows or not frames:
        block["reason"]="NO_ROWS_OR_FRAMES"
        for row in rows:
            row["up_p_up_raw"]=float("nan");row["up_p_up"]=float("nan")
        return block
    if macro_frames is None:
        block["reason"]="NO_MACRO_FRAMES"
        for row in rows:
            row["up_p_up_raw"]=float("nan");row["up_p_up"]=float("nan")
        return block
    try:
        from elite_up_gate import attach_to_rows,build_gate_predictions
        gate=build_gate_predictions({cohort:frames},macro_frames,flow_frames,cohorts=(cohort,))
        attach_to_rows(rows,gate["predictions"],cohort,horizon=UP_GATE_HORIZON)
        available=sum(1 for row in rows if np.isfinite(_finite(row.get("up_p_up_raw"))))
        available_rows=[row for row in rows if np.isfinite(_finite(row.get("up_p_up_raw")))]
        block.update({"status":"EVALUATED","rows_n":len(rows),"rows_with_probability_n":available,
            "gate_available_from":min((row["signal_date"] for row in available_rows),default=None),
            "model":gate["report"].get("model"),"rule":gate["report"].get("rule"),
            "accuracy":gate["report"]["cohorts"].get(cohort,{})})
        progress(f"ELITE_UP_GATE {cohort} rows={len(rows)} with_p_up={available}")
    except Exception as exc:
        block.update({"status":"FAILED","error":f"{type(exc).__name__}: {str(exc)[:300]}"})
        for row in rows:
            row["up_p_up_raw"]=float("nan");row["up_p_up"]=float("nan")
        progress(f"ELITE_UP_GATE_FAILED {cohort} {type(exc).__name__}: {str(exc)[:160]}")
    return block


def _up_gate_sensitivity(rows):
    """Volume x UP-probability grid, so a single chosen cut is not the only number."""
    table={}
    for volume_min,p_min in UP_GATE_SENSITIVITY:
        accepted=[]
        for row in rows:
            if row.get("market_regime")=="RISK_OFF":
                continue
            volume=_finite(row.get("elite_volume_ratio"));rsi=_finite(row.get("signal_rsi"))
            near=_finite(row.get("elite_dist_from_60d_high_pct"));inst=_finite(row.get("flow_inst_5d_to_turnover"))
            if not (np.isfinite(near) and near>=NEAR_HIGH_MAX_PCT and np.isfinite(inst) and inst>0):
                continue
            if not (np.isfinite(rsi) and RSI_MIN<=rsi<=RSI_MAX and np.isfinite(volume) and volume>=volume_min):
                continue
            if not up_gate_accepts(row,p_min):
                continue
            accepted.append(row)
        accepted=_resolve_non_overlapping(accepted)
        entry={"volume_min":volume_min,"p_up_min":p_min,"periods":{}}
        for period in PERIODS:
            entry["periods"][period]=_stage_metrics(_period(accepted,period))
        entry["all_history"]=_stage_metrics(accepted)
        table[f"vol{volume_min}_up{p_min}"]=entry
    return table


def _recent_signal(rows,window_days=30):
    """What the app would show next to a fresh signal: the rule's own history."""
    if not rows:
        return {"status":"NO_CANDIDATES"}
    latest=max(row["signal_date"] for row in rows)
    cutoff=str(pd.Timestamp(latest).date()-timedelta(days=window_days))
    recent=[row for row in rows if cutoff<=row["signal_date"]<=latest]
    elite=[row for row in recent if row.get("elite_flags",{}).get("elite_core")]
    history=_stage_metrics(_resolve_non_overlapping(
        [row for row in rows if row.get("elite_flags",{}).get("elite_core")]))
    return {"status":"EVALUATED","latest_signal_date":latest,"window_days":window_days,
        "signals_n":len(recent),"elite_signals_n":len(elite),
        "elite_tickers":[row["ticker"] for row in elite][:20],
        "rule_history":history,
        "display":"이 신호는 같은 조건의 과거 신호 중 승률 {win}% · 평균 {mean}% (n={n}, 2016~2026)".format(
            win=history["win_rate_pct"],mean=history["mean_net_pct"],n=history["trades"])}
