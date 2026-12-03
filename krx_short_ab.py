"""KRX 공매도 순보유잔고 피처의 증분 예측력 A/B.

실험 1) 3방향(UP/DOWN/SIDEWAYS) 확률모델: 기준선(가격 피처 15개) vs 처리군(+공매도 잔고 피처 6개)
        - direction3.py와 같은 라벨(10세션, ±3%), 같은 prequential(선행 학습) 방식.
        - 학습 라벨은 '관측 가능일(label_available_date) < 신호일' 조건만 사용(미래 누수 차단).
실험 2) 레포 engine.evaluate()의 매수 신호로 만든 실제 트레이드(다음날 시가 진입, 10일/손절/목표)
        - 기준선: 신호 전부
        - 처리군: 공매도 잔고 게이트(과밀 숏 제외)를 통과한 신호만
공매도 피처는 모두 t-3영업일 값(공표 지연 T+2 + 안전 여유 1세션)만 사용한다.
"""
import os, json, math, glob
import numpy as np, pandas as pd
import FinanceDataReader as dr

import engine
from reference_indicators import add_reference_indicators
import krx_short_features as K
from audit_300 import simulate_exit, metrics
from trade_execution import entry_quality

START_PRICE="2023-05-01"; END_PRICE="2026-12-02"
HORIZON=10; BAND=3.0; WARMUP=240; STEP=2; TRAIN_MIN=90
TRAIN_END="2025-11-01"; VALID_END="2026-04-01"; EVAL_END="2026-11-01"
CACHE="data/krx_short/price_cache.parquet"

BASE_KEYS=("rsi","adx","atr_pct","ma20_ma60","vol_ratio","ret5","macdh_atr","price_ma200",
           "bb_pos","rsi_w","adx_w","cmf20","donch20","roc20","bbw")
SHORT_KEYS=("sb_ratio","sb_ratio_5d_chg","sb_ratio_20d_chg","sb_ratio_z60","sb_ratio_pct60","sb_qty_20d_chg")
CENTERS=dict(rsi=55,adx=25,atr_pct=2.5,ma20_ma60=2,vol_ratio=1.3,ret5=2,macdh_atr=0,price_ma200=0,
             bb_pos=0,rsi_w=55,adx_w=25,cmf20=0,donch20=.5,roc20=0,bbw=8,
             sb_ratio=1.0,sb_ratio_5d_chg=0.0,sb_ratio_20d_chg=0.0,sb_ratio_z60=0.0,
             sb_ratio_pct60=0.5,sb_qty_20d_chg=0.0)
SCALES=dict(rsi=20,adx=20,atr_pct=3,ma20_ma60=4,vol_ratio=1.5,ret5=8,macdh_atr=3,price_ma200=1,
            bb_pos=1,rsi_w=20,adx_w=20,cmf20=.25,donch20=.35,roc20=10,bbw=8,
            sb_ratio=1.5,sb_ratio_5d_chg=0.5,sb_ratio_20d_chg=1.2,sb_ratio_z60=1.2,
            sb_ratio_pct60=0.3,sb_qty_20d_chg=0.5)

def load_universe():
    from universe import AUDIT_63_KOSPI, AUDIT_63_KOSDAQ
    return [(c,"KR") for c in AUDIT_63_KOSPI]+[(c,"KQ") for c in AUDIT_63_KOSDAQ]

def prices():
    if os.path.exists(CACHE):
        return pd.read_parquet(CACHE)
    rows=[]
    for code,mkt in load_universe():
        try:
            df=dr.DataReader(code,START_PRICE,END_PRICE)
        except Exception as e:
            print("price fail",code,e); continue
        if df is None or df.empty: continue
        df=df[["Open","High","Low","Close","Volume"]].dropna()
        df["code"]=code; df["market"]=mkt
        df.index.name="date"
        rows.append(df.reset_index())
    out=pd.concat(rows).reset_index(drop=True)
    out["date"]=pd.to_datetime(out["date"])
    out.to_parquet(CACHE)
    return out

def frames(px):
    fr={}
    for (code,mkt),g in px.groupby(["code","market"]):
        g=g.sort_values("date").set_index("date")
        x=engine.compute(g)
        try: x=add_reference_indicators(x)
        except Exception: pass
        fr[code]=(x,mkt)
    return fr

def direction_rows(frames, short):
    rows=[]
    for code,(x,mkt) in frames.items():
        n=len(x)
        for i in range(WARMUP,n-HORIZON,STEP):
            d=pd.Timestamp(x.index[i]); ds=str(d.date())
            if ds>=EVAL_END: break
            r=x.iloc[i]
            try:
                close=float(r.Close); due=float(x.Close.iloc[i+HORIZON])
                p5=float(x.Close.iloc[i-5]); p200=float(r.MA200); ma60=float(r.MA60)
                atr=float(r.ATR); v20=float(r.VOL20); sd=float(r.BBUP-r.BBLOW)
                if min(close,due,p5,p200,ma60,atr,v20,sd)<=0: continue
                f=dict(rsi=float(r.RSI),adx=float(r.ADX),atr_pct=100*atr/close,
                       ma20_ma60=100*(float(r.MA20)/ma60-1),vol_ratio=float(r.Volume)/v20,
                       ret5=100*(close/p5-1),macdh_atr=float(r.MACDH)/atr,
                       price_ma200=100*(close/p200-1),bb_pos=2*(close-float(r.BBLOW))/sd-1,
                       rsi_w=float(r.get("RSI_WILDER",np.nan)),adx_w=float(r.get("ADX_WILDER",np.nan)),
                       cmf20=float(r.get("CMF20",np.nan)),donch20=float(r.get("DONCHIAN20_POS",np.nan)),
                       roc20=float(r.get("ROC20",np.nan)),bbw=float(r.get("BBWIDTH20_PCT",np.nan)))
            except (TypeError,ValueError,ZeroDivisionError,KeyError,AttributeError):
                continue
            if not all(np.isfinite(v) for v in f.values()): continue
            fw=100*(due/close-1)
            label="UP" if fw>BAND else ("DOWN" if fw<-BAND else "SIDEWAYS")
            rows.append(dict(code=code,market=mkt,signal_date=ds,
                             label_date=str(pd.Timestamp(x.index[i+HORIZON]).date()),
                             fwd=fw,label=label,**f))
    df=pd.DataFrame(rows)
    # 공매도 피처 병합 (이미 lag 적용됨)
    if short is not None:
        df["signal_date"]=pd.to_datetime(df["signal_date"])
        df=df.merge(short.rename(columns={"date":"signal_date"}),
                    left_on=["code","signal_date"],right_on=["code","signal_date"],how="left")
    return df

class Model:
    """3-class softmax + AdaGrad, direction3.OnlineDirectionModel과 같은 학습 규칙."""
    LAB=("UP","DOWN","SIDEWAYS")
    def __init__(self,keys,lr=.13,l2=.06,prior_mix=.15,sw=1.0):
        self.keys=keys; d=len(keys)+1
        self.W=[[0.]*d for _ in self.LAB]; self.G=[[4.]*d for _ in self.LAB]
        self.lr=lr; self.l2=l2; self.pm=prior_mix; self.sw=sw
        self.counts=[0,0,0]; self.samples=0
    def vec(self,row,short_missing=False):
        x=[1.0]
        for k in self.keys:
            v=row.get(k,float("nan"))
            if v is None or not np.isfinite(v):
                v=0.0 if k in SHORT_KEYS else CENTERS[k]
            x.append(max(-3.,min(3.,(v-CENTERS[k])/SCALES[k])))
        return x
    def probs(self,v):
        top=max(sum(w*a for w,a in zip(ws,v)) for ws in self.W)
        e=[math.exp(sum(w*a for w,a in zip(ws,v))-top) for ws in self.W]
        s=sum(e); p=[x/s for x in e]
        if self.samples<1: return p
        n=self.samples+3; pr=[(c+1)/n for c in self.counts]
        return [(1-self.pm)*a+self.pm*b for a,b in zip(p,pr)]
    def update(self,v,label):
        j=self.LAB.index(label)
        old=self.probs(v)
        for k in range(3):
            for m,a in enumerate(v):
                g=(old[k]-(1. if k==j else 0.))*a
                if m: g+=self.l2*self.W[k][m]
                if j==2: g*=self.sw
                self.G[k][m]+=g*g
                self.W[k][m]-=self.lr*g/math.sqrt(self.G[k][m])
        self.samples+=1; self.counts[j]+=1

def brier(probs,label):
    j=Model.LAB.index(label)
    return sum((p-(1. if i==j else 0.))**2 for i,p in enumerate(probs))

def prequential(rows, keys, name):
    """라벨 공개일 < 신호일 인 표본만 학습. 구간별 성과 집계."""
    rows=rows.copy()
    rows["lbl"]=pd.to_datetime(rows["label_date"]); rows["sig"]=pd.to_datetime(rows["signal_date"])
    order=rows.sort_values(["sig","code"]).to_dict("records")
    ready=sorted(rows.to_dict("records"),key=lambda r:(r["lbl"],r["code"]))
    import heapq
    pend=[(r["lbl"],i,r) for i,r in enumerate(ready)]; heapq.heapify(pend)
    m=Model(keys)
    stats={}
    def S(period,mkt):
        return stats.setdefault((period,mkt),{"n":0,"correct":0,"brier":0.0,
            "cls":{l:{"tp":0,"pred":0,"act":0} for l in Model.LAB}})
    for r in order:
        while pend and pend[0][0] < r["sig"]:
            _,_,done=heapq.heappop(pend)
            m.update(m.vec(done),done["label"])
        if m.samples<TRAIN_MIN: continue
        p=m.probs(m.vec(r)); ni=int(np.argmax(p)); lab=r["label"]
        period=("train" if r["sig"]<pd.Timestamp(TRAIN_END) else
                "validation" if r["sig"]<pd.Timestamp(VALID_END) else "diagnostic")
        for k in [(period,"all"),(period,r["market"])]:
            s=S(*k); s["n"]+=1; s["brier"]+=brier(p,lab)
            s["correct"]+=int(Model.LAB[ni]==lab)
            s["cls"][lab]["act"]+=1; s["cls"][Model.LAB[ni]]["pred"]+=1
            if Model.LAB[ni]==lab: s["cls"][lab]["tp"]+=1
    out={}
    for (period,mkt),s in stats.items():
        if not s["n"]: continue
        f1=[]
        for l in Model.LAB:
            c=s["cls"][l]
            pr=c["tp"]/c["pred"] if c["pred"] else 0; rc=c["tp"]/c["act"] if c["act"] else 0
            f1.append(2*pr*rc/(pr+rc) if pr+rc else 0)
        out[f"{period}_{mkt}"]={"n":s["n"],"acc":round(100*s["correct"]/s["n"],2),
            "brier":round(s["brier"]/s["n"],5),"macro_f1":round(100*sum(f1)/3,2),
            "actual":{l:s["cls"][l]["act"] for l in Model.LAB}}
    return name,out

def trade_audit(frames, short_feat, gate_z=1.0):
    """engine.evaluate 매수신호 → 다음 시가 진입. 공매도 게이트 유무 비교."""
    base=[]; gated=[]
    for code,(x,mkt) in frames.items():
        sf=short_feat[short_feat.code==code].set_index("date")
        blocked=-1
        for t in range(WARMUP,len(x)-HORIZON*2,5):
            if t<=blocked: continue
            d=pd.Timestamp(x.index[t]); ds=str(d.date())
            if ds>=EVAL_END: continue
            try: info=engine.evaluate(x.iloc[:t+1],market=mkt,flow=None)
            except Exception: continue
            if info.get("signal") not in ("연구용 매수 후보·실거래 미승인","연구용 후보·위험조건 미충족"): continue
            op=float(x.Open.iloc[t+1]); ref=float(info.get("price") or x.Close.iloc[t])
            stop=info.get("stop"); tgt=info.get("trade_target")
            if stop is None or tgt is None or op<=0: continue
            if abs(op/ref-1)>0.025: continue
            chk=entry_quality(op,float(stop),float(tgt),reference=ref)
            if not chk["accepted"]: continue
            oc=simulate_exit(x,t,op,float(stop),float(tgt))
            if oc is None: continue
            blocked=oc["exit_index"]
            tr=dict(ticker=code,market=mkt,signal_date=ds,
                    entry_date=str(pd.Timestamp(x.index[t+1]).date()),**oc)
            z=np.nan; pct=np.nan
            if ds in sf.index:
                z=float(sf.loc[ds,"sb_ratio_z60"]); pct=float(sf.loc[ds,"sb_ratio_pct60"])
            tr["sb_z60"]=z; tr["sb_pct60"]=pct
            base.append(tr)
            if not (np.isfinite(z) and z>gate_z):   # 과밀 숏(잔고 z>1) 제외
                gated.append(tr)
    return base,gated

def main():
    px=prices(); fr=frames(px)
    panel=K.load_panel(); short=K.build_features(panel)
    print("frames",len(fr),"short rows",len(short))
    rows=direction_rows(fr, short)
    print("direction rows",len(rows), rows.signal_date.min(), rows.signal_date.max())
    res={}
    _,a=prequential(rows, BASE_KEYS, "baseline")
    _,b=prequential(rows, BASE_KEYS+SHORT_KEYS, "short")
    res["direction"]={"baseline":a,"treatment":b}
    base,gate=trade_audit(fr,short)
    res["trades"]={"baseline":metrics(base),"gate_z60_1.0":metrics(gate),"n_all":len(base)}
    print(json.dumps(res,ensure_ascii=False,indent=2))
    os.makedirs("data/krx_short",exist_ok=True)
    json.dump(res,open("data/krx_short/ab_result.json","w"),ensure_ascii=False,indent=2)

if __name__=="__main__":
    main()
