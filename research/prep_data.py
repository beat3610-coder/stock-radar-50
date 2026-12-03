"""Load the KOSPI top-100 research panel (prices, investor flows, macro regime)."""
import json, pickle, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from naver_api_universe import naver_api_top100
from providers import get_historical_prices, get_historical_investor_flows, get_market_series_bundle
from market_context import _macro_indicators, _macro_feature_row

SAMPLE_START="2016-01-01"; HOLDOUT_END="2026-11-01"
OUT=Path(__file__).resolve().parent/"panel.pkl"

def main():
    t0=time.time()
    items,src=naver_api_top100("KR")
    print("universe",len(items),src,flush=True)
    frames={};fail=[];sources={}
    def work(it):
        f,s=get_historical_prices(it[0],"KR",start_date=SAMPLE_START,min_bars=250)
        return it[0],f,s
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs=[pool.submit(work,it) for it in items]
        for fu in as_completed(futs):
            try:
                c,f,s=fu.result(); frames[c]=f; sources[c]=s
            except Exception as e:
                fail.append(str(e)[:200])
    print("prices",len(frames),"fail",len(fail),fail[:3],flush=True)
    flows={};ffail=[]
    def fwork(it):
        f,s=get_historical_investor_flows(it[0],start_date="2015-12-01"); return it[0],f,s
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs=[pool.submit(fwork,it) for it in items]
        for fu in as_completed(futs):
            try:
                c,f,s=fu.result(); flows[c]=f
            except Exception as e:
                ffail.append(f"{c}:{str(e)[:120]}")
    print("flows",len(flows),"fail",len(ffail),ffail[:3],flush=True)
    macro,diag=get_market_series_bundle(start_date=SAMPLE_START,end_date="2026-12-04")
    print("macro",{k:(v["status"],v["observations"]) for k,v in diag.items()},flush=True)
    days=sorted({str(pd.Timestamp(d).date()) for f in frames.values() for d in f.index})
    ind=_macro_indicators(macro)
    regime={d:_macro_feature_row(pd.Timestamp(d),"KOSPI",macro,ind)["market_regime"] for d in days}
    print("regime days",len(regime),pd.Series(regime).value_counts().to_dict(),flush=True)
    pickle.dump({"items":items,"frames":frames,"flows":flows,"sources":sources,
                 "regime":regime,"price_failures":fail,"flow_failures":ffail,
                 "universe_source":src},open(OUT,"wb"))
    print("saved",OUT,f"{time.time()-t0:.0f}s",flush=True)

if __name__=="__main__": main()
