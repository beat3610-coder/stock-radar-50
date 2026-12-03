"""Three-way UP-probability gate on top of the elite buy filter (research only).

The elite (S/A) research in ``elite_filter_audit`` reached 54.4% (S) and 66.7%
(S+) development win rate on the KOSPI cohort. This module asks a narrower
question: does the shipped three-way direction model's UP probability -- the
band_regression model the audit selects (fixed three-way horizon 20 sessions,
2-year causal refits, development-fitted temperature and forecast scale) --
separate the winning elite trades enough to lift the elite tier over 70%?

Everything here is causal: a signal-day probability uses a model fitted only on
labels whose horizon closed strictly before the refit anchor, and every
threshold below was fixed on the development window (2016-01-01..2025-11-01)
before validation and diagnostic windows were read. Nothing here is live
approved and no existing rule (main 9-column table, 4-stage badge, B+D+E
ladder) is touched.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from engine import compute
from expanded_direction_audit import (range_position, BandRegressionModel, FEATURES, MACRO_FEATURES, FLOW_FEATURES,
    RELATIVE_FEATURES, TRAIN_END, VALID_END, HOLDOUT_END, MIN_TRAIN, SIDEWAYS_TARGET_SHARE,
    PREDICTION_SCALE_GRID, PREDICTION_SCALE_MIN_BRIER_GAIN, _apply_temperature,
    _band_probabilities, _fit_temperature, _refit_anchor)
from market_context import _flow_features, _macro_feature_row, _macro_indicators

SAMPLE_START="2016-01-01"
COST_PCT=.35
# Fixed before the gate was measured, from the elite development evidence only:
# 1.8x volume keeps the S+ shape but is the widest volume cut that stays above
# 70% development win rate, and 0.40 is a round probability a person can read
# off the screen ("the model gives 20-session +3% UP at least 40%").
WIDE_VOLUME_MIN=1.8
UP_GATE_MIN=0.40
# The 10-session horizon is the declared three-way label; the audit selects 20
# sessions by development IC. Both are reported, 20 is the gate.
GATE_HORIZONS=(20,10)
MIN_TRAIN_ROWS=MIN_TRAIN

BASE16=("ret5","ret20","ret60","ret120","atr_pct","vol20_pct","rsi","ma20_gap","ma60_gap",
        "ma200_gap","turnover_ratio","volume_flow5","gap_pct","intraday_strength20","range_pos_20")
XS=("xs_ret20","xs_ret60","xs_volatility20","xs_turnover20")
SCALE_ENABLED=("KOSPI",)


def _ticker_features(frame):
    x=compute(frame)
    close=x.Close.astype(float); rets=close.pct_change(); volume=x.Volume.astype(float)
    turnover=close*volume; atr=x.ATR.astype(float)
    high=x.High.astype(float); low=x.Low.astype(float); op=x.Open.astype(float)
    vol20=rets.rolling(20,min_periods=20).std(ddof=0)*100
    tv20=turnover.rolling(20,min_periods=20).mean()
    f=pd.DataFrame(index=x.index)
    f["ret5"]=100*(close/close.shift(5)-1); f["ret20"]=100*(close/close.shift(20)-1)
    f["ret60"]=100*(close/close.shift(60)-1); f["ret120"]=100*(close/close.shift(120)-1)
    f["atr_pct"]=100*atr/close; f["vol20_pct"]=vol20; f["rsi"]=x.RSI.astype(float)
    f["ma20_gap"]=100*(close/x.MA20-1); f["ma60_gap"]=100*(close/x.MA60-1)
    f["ma200_gap"]=100*(close/x.MA200-1)
    f["turnover_ratio"]=turnover/tv20.where(tv20>0)
    v5=volume.rolling(5,min_periods=5).sum()
    f["volume_flow5"]=(np.sign(rets)*volume).rolling(5,min_periods=5).sum()/v5.where(v5>0)
    f["gap_pct"]=100*(op/close.shift(1)-1)
    f["intraday_strength20"]=((close-low)/(high-low).replace(0,np.nan)).rolling(20,min_periods=20).mean()
    f["range_pos_20"]=range_position(close)
    return f,vol20,close,op


def _labels(close,op,vol20,horizon):
    entry=op.shift(-1)
    gap_ok=(entry/close-1).abs()<=0.04
    net=(100*(close.shift(-horizon)/entry-1)-COST_PCT).where(gap_ok)
    return net


def build_panel(frames,macro_frames,flow_frames,cohort):
    """Dense signal-day feature panel for one cohort (all sessions, not a step)."""
    names=sorted(frames)
    dates=sorted({pd.Timestamp(d).normalize() for t in names for d in frames[t].index})
    didx={d:i for i,d in enumerate(dates)}
    T=len(names); D=len(dates)
    F={k:np.full((T,D),np.nan,dtype=np.float32) for k in BASE16}
    FL={k:np.full((T,D),np.nan,dtype=np.float32) for k in FLOW_FEATURES}
    VOL=np.full((T,D),np.nan,dtype=np.float32)
    LAB={h:np.full((T,D),np.nan,dtype=np.float32) for h in GATE_HORIZONS}
    for ti,tick in enumerate(names):
        frame=frames[tick]
        f,vol20,close,op=_ticker_features(frame)
        pos=np.asarray([didx[pd.Timestamp(d).normalize()] for d in f.index])
        for k in BASE16:
            F[k][ti,pos]=np.asarray(f[k],dtype=float).astype(np.float32)
        VOL[ti,pos]=np.asarray(vol20,dtype=float).astype(np.float32)
        for h in GATE_HORIZONS:
            LAB[h][ti,pos]=np.asarray(_labels(close,op,vol20,h),dtype=float).astype(np.float32)
        fl=_flow_features(frame,(flow_frames or {}).get(tick))
        for k in FLOW_FEATURES:
            FL[k][ti,pos]=np.asarray(fl[k] if k in fl else np.nan,dtype=float).astype(np.float32)
    for key,src in (("xs_ret20","ret20"),("xs_ret60","ret60"),
                    ("xs_volatility20","vol20_pct"),("xs_turnover20","turnover_ratio")):
        F[key]=pd.DataFrame(F[src]).rank(axis=0,pct=True,method="average").to_numpy(dtype=np.float32)
    ind=_macro_indicators(macro_frames)
    macro={}
    for i,d in enumerate(dates):
        macro[i]=_macro_feature_row(d,cohort,macro_frames,ind)
    for k in MACRO_FEATURES:
        vec=np.full(D,np.nan,dtype=np.float32)
        for i in range(D):
            v=macro[i].get(k,np.nan)
            if v is None or (isinstance(v,float) and not np.isfinite(v)):
                if k=="market_risk_off" and macro[i].get("market_regime")=="UNKNOWN":
                    vec[i]=np.nan
                continue
            try:vec[i]=float(v)
            except (TypeError,ValueError):pass
        F[k]=np.repeat(vec[None,:],T,axis=0)
    idx20=np.asarray([macro[i].get("market_index_return_20d_pct",np.nan) for i in range(D)],float)
    idx60=np.asarray([macro[i].get("market_index_return_60d_pct",np.nan) for i in range(D)],float)
    idx120=np.asarray([macro[i].get("_benchmark_return_120d_pct",np.nan) for i in range(D)],float)
    F["excess_return_20d_pct"]=(F["ret20"].astype(float)-idx20[None,:]).astype(np.float32)
    F["excess_return_60d_pct"]=(F["ret60"].astype(float)-idx60[None,:]).astype(np.float32)
    F["excess_return_120d_pct"]=(F["ret120"].astype(float)-idx120[None,:]).astype(np.float32)
    F.update(FL)
    F["volatility_unit_pct"]=VOL
    return {"tickers":names,"dates":dates,"T":T,"D":D,"F":F,"LAB":LAB,
            "regime":[macro[i].get("market_regime","UNKNOWN") for i in range(D)]}


def freeze_k(panel):
    z=[]
    for h in GATE_HORIZONS:
        lab=panel["LAB"][h].astype(float); vol=panel["F"]["volatility_unit_pct"].astype(float)
        ok=np.isfinite(lab)&np.isfinite(vol)&(vol>0)
        for di,d in enumerate(panel["dates"]):
            j=di+h
            if j>=len(panel["dates"]) or _day(panel["dates"][j])>=TRAIN_END:
                continue
            col=ok[:,di]
            if col.any():z.append(np.abs(lab[col,di])/vol[col,di])
    return float(np.quantile(np.concatenate(z),SIDEWAYS_TARGET_SHARE)) if z else None


def _day(value):
    return pd.Timestamp(value).date().isoformat()


def _valid_label_dates(panel,horizon):
    """Date a label becomes observable, per date column (None past the sample)."""
    out=[]
    for di in range(panel["D"]):
        j=di+horizon
        out.append(_day(panel["dates"][j]) if j<panel["D"] else None)
    return out


def fit_gate(panel,cohort,horizon,k):
    """Causal band-regression UP probability for every panel cell of one horizon."""
    T,D=panel["T"],panel["D"]
    X=np.stack([panel["F"][key] for key in FEATURES],axis=-1).astype(np.float32)
    lab=panel["LAB"][horizon].astype(float)
    volu=panel["F"]["volatility_unit_pct"].astype(float)
    band=(k*volu).astype(np.float32)
    net=lab
    cls=np.where(net>band,2,np.where(net<-band,0,1)).astype(np.int8)
    lab_available=_valid_label_dates(panel,horizon)
    mu=np.full((T,D),np.nan,dtype=np.float32); sigma=np.full((T,D),np.nan,dtype=np.float32)
    signal_dates=[_day(d) for d in panel["dates"]]
    anchors=np.asarray([_refit_anchor(d) for d in signal_dates],dtype=object)
    lab_avail=np.asarray([lab_available[di] or "9999-12-31" for di in range(D)],dtype=object)
    fits={}
    for anchor in sorted(set(anchors)):
        cols=np.where(anchors==anchor)[0]
        # A label is usable only if its own horizon closed before the anchor.
        keep_cols=np.asarray([c for c in range(D) if lab_avail[c]<anchor])
        if not len(keep_cols):
            continue
        sub=lab[:,keep_cols]; ok=np.isfinite(sub)
        if int(ok.sum())<MIN_TRAIN_ROWS:
            continue
        ti,di=np.where(ok)
        Xpast=X[ti,keep_cols[di]]
        y=sub[ok]
        classes=set(cls[:,keep_cols][ok].tolist())
        if len(classes)<3:
            continue
        model=BandRegressionModel(); model.fit(Xpast,y.astype(float))
        Xeval=X[:,cols].reshape(-1,len(FEATURES))
        m=model.routine.predict(Xeval).reshape(T,len(cols))
        mu[:,cols]=m.astype(np.float32); sigma[:,cols]=np.float32(model.sigma)
        fits[str(anchor)]={"train_rows":int(ok.sum()),"sigma":float(model.sigma)}
    probs=_band_grid(mu,sigma,band)
    return {"mu":mu,"sigma":sigma,"band":band,"probs":probs,"fits":fits,
            "label_vol":cls,"label_ok":np.isfinite(lab),"lab_avail":lab_avail,
            "anchors":anchors,"signal_dates":signal_dates}


def _band_grid(mu,sigma,band):
    T,D=mu.shape
    flat_mu=mu.reshape(-1); flat_sigma=sigma.reshape(-1); flat_band=band.reshape(-1)
    ok=np.isfinite(flat_mu)&np.isfinite(flat_sigma)&np.isfinite(flat_band)
    out=np.full((flat_mu.size,3),np.nan)
    if ok.any():
        out[ok]=_band_probabilities(flat_mu[ok],flat_sigma[ok],flat_band[ok])
    return out.reshape(T,D,3)


def _dev_mask(fit,panel):
    T,D=panel["T"],panel["D"]
    dates=np.asarray([_day(d) for d in panel["dates"]])
    lab=fit["lab_avail"]
    dev=(dates[None,:]<TRAIN_END)&(lab[None,:]<TRAIN_END)
    val=(dates[None,:]>=TRAIN_END)&(dates[None,:]<VALID_END)&(lab[None,:]<VALID_END)
    dia=(dates[None,:]>=VALID_END)&(lab[None,:]<HOLDOUT_END)
    return dev,val,dia


def calibrate(fit,panel,cohort):
    """Development-OOF temperature and (KOSPI) forecast scale, then P(UP)."""
    dev,val,dia=_dev_mask(fit,panel)
    probs=fit["probs"]; cls=fit["label_vol"]
    ok=np.isfinite(probs[:,:,0])&fit["label_ok"]
    names=("DOWN","SIDEWAYS","UP")
    dev_rows=dev&ok
    temp_rows=[{"label_vol":names[int(c)]} for c in cls[dev_rows]]
    temp=_fit_temperature(temp_rows,probs[dev_rows])
    temperature=float(temp.get("temperature",1.0) or 1.0)
    scaled=probs
    scale=1.0
    if cohort in SCALE_ENABLED:
        y=np.eye(3)[cls[dev_rows]]
        grid={}
        for sc in PREDICTION_SCALE_GRID:
            p=_band_grid(fit["mu"]*sc,fit["sigma"],fit["band"])[dev_rows]
            grid[float(sc)]=float(np.mean(np.sum((p-y)**2,axis=1)))
        best=min(grid,key=grid.get)
        if grid[best]<grid[1.0]-PREDICTION_SCALE_MIN_BRIER_GAIN:
            scale=float(best)
            scaled=_band_grid(fit["mu"]*scale,fit["sigma"],fit["band"])
            temp2=_fit_temperature(temp_rows,scaled[dev_rows])
            temperature=float(temp2.get("temperature",1.0) or 1.0)
    calibrated=np.full_like(scaled,np.nan)
    if ok.any():
        calibrated[ok]=_apply_temperature(scaled[ok],temperature)
    return {"raw":probs,"calibrated":calibrated,"temperature":temperature,"scale":scale,
            "dev_rows_n":int(dev_rows.sum())}


def _accuracy(probs,cls,mask):
    if not mask.any():return None
    p=probs[mask]; y=cls[mask]
    return round(float(100*(p.argmax(axis=1)==y).mean()),2),int(mask.sum())


def build_gate_predictions(frames_by_cohort,macro_frames,flow_frames,cohorts=("KOSPI","KOSDAQ")):
    """Per-cohort UP probabilities for every (ticker, signal date) in the pool."""
    report={"status":"RESEARCH_ONLY_NOT_LIVE_APPROVED",
            "rule":{"gate":"three-way band model UP probability >= %.2f" % UP_GATE_MIN,
                    "wide_volume_min":WIDE_VOLUME_MIN,
                    "horizons":"20 sessions (development-IC selected) reported beside 10 (declared)",
                    "selection":"thresholds fixed on the development window 2016-01-01..2025-11-01 only; validation and diagnostic are report-only"},
            "model":"band_regression (audit-selected) on the same 46 frozen features; 24-month causal refit anchors; labels observable strictly before the anchor; out-of-fold residual sigma; development-OOF temperature and (KOSPI) forecast scale",
            "cohorts":{}}
    predictions={}
    for cohort in cohorts:
        frames=frames_by_cohort.get(cohort) or {}
        if not frames:
            continue
        panel=build_panel(frames,macro_frames,flow_frames,cohort)
        k=freeze_k(panel)
        if k is None:
            report["cohorts"][cohort]={"status":"NO_DEVELOPMENT_LABELS"}
            continue
        entry={"k":round(k,4),"tickers":len(panel["tickers"]),"dates":panel["D"],"horizons":{}}
        predictions[cohort]={"tickers":panel["tickers"],
                             "dates":[_day(d) for d in panel["dates"]]}
        for horizon in GATE_HORIZONS:
            fit=fit_gate(panel,cohort,horizon,k)
            cal=calibrate(fit,panel,cohort)
            dev,val,dia=_dev_mask(fit,panel)
            ok=np.isfinite(fit["probs"][:,:,0])&fit["label_ok"]
            cls=fit["label_vol"]
            entry["horizons"][str(horizon)]={
                "refit_anchors":len(fit["fits"]),
                "raw_accuracy":{ "development":_accuracy(fit["probs"],cls,dev&ok),
                                 "validation":_accuracy(fit["probs"],cls,val&ok),
                                 "diagnostic":_accuracy(fit["probs"],cls,dia&ok)},
                "calibrated_accuracy":{"development":_accuracy(cal["calibrated"],cls,dev&ok),
                                       "validation":_accuracy(cal["calibrated"],cls,val&ok),
                                       "diagnostic":_accuracy(cal["calibrated"],cls,dia&ok)},
                "temperature":round(float(cal["temperature"]),4),"forecast_scale":cal["scale"],
                "dev_rows_n":cal["dev_rows_n"],
                "mean_up_pct":{"raw_dev":round(float(100*np.nanmean(fit["probs"][:,:,2][dev&ok])),2),
                               "calibrated_dev":round(float(100*np.nanmean(cal["calibrated"][:,:,2][dev&ok])),2)}}
            predictions[cohort][horizon]={
                "raw":fit["probs"][:,:,2],"calibrated":cal["calibrated"][:,:,2],
                "down_raw":fit["probs"][:,:,0],"down_calibrated":cal["calibrated"][:,:,0],
                "mu":fit["mu"],"band":fit["band"]}
        report["cohorts"][cohort]=entry
    return {"report":report,"predictions":predictions}


def attach_to_rows(rows,predictions,cohort,horizon=20,volume_min=WIDE_VOLUME_MIN,p_min=UP_GATE_MIN,
        extra_horizons=(10,)):
    """Attach UP-gate fields to elite candidate rows (no outcome information).

    ``up_p_up_raw`` is the gate column (20 sessions). The 10-session and
    calibrated columns ride along so the report can show that the horizon and
    the calibration choice are not what produce the result.
    """
    cohort_pred=predictions.get(cohort) or {}
    pred=cohort_pred.get(horizon)
    if pred is None:
        for row in rows:
            row["up_gate_available"]=0.0; row["up_p_up_raw"]=float("nan")
            row["up_p_up"]=float("nan")
        return rows
    tickers=cohort_pred.get("tickers") or []
    dates=cohort_pred.get("dates") or []
    t_pos={t:i for i,t in enumerate(tickers)}
    d_pos={d:i for i,d in enumerate(dates)}
    for row in rows:
        ti=t_pos.get(row.get("ticker")); di=d_pos.get(row.get("signal_date"))
        if ti is None or di is None:
            row["up_gate_available"]=0.0; row["up_p_up_raw"]=float("nan"); row["up_p_up"]=float("nan")
            continue
        raw=float(pred["raw"][ti,di]); cal=float(pred["calibrated"][ti,di])
        row["up_p_up_raw"]=raw if np.isfinite(raw) else float("nan")
        row["up_p_up"]=cal if np.isfinite(cal) else float("nan")
        row["up_p_down_raw"]=float(pred["down_raw"][ti,di]) if np.isfinite(pred["down_raw"][ti,di]) else float("nan")
        row["up_gate_available"]=float(np.isfinite(raw) or np.isfinite(cal))
        for other in extra_horizons:
            alt=(predictions.get(cohort) or {}).get(other)
            if alt is None:
                continue
            row[f"up_p_up_raw_h{other}"]=float(alt["raw"][ti,di]) if np.isfinite(alt["raw"][ti,di]) else float("nan")
            row[f"up_p_up_h{other}"]=float(alt["calibrated"][ti,di]) if np.isfinite(alt["calibrated"][ti,di]) else float("nan")
    return rows


def gate_accepts(row,p_min=UP_GATE_MIN):
    value=row.get("up_p_up_raw")
    try:value=float(value)
    except (TypeError,ValueError):return False
    return bool(np.isfinite(value) and value>=p_min)
