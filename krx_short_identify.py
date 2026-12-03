"""다운로드된 KRX CSV를 종목코드별로 식별·정리하는 도구.

KRX CSV에는 종목명이 없고 파일명도 요청 순서와 어긋날 수 있다. 그래서
'시가총액 ÷ 상장주식수 = 종가'라는 성질을 이용해 후보 종목의 실제 종가 시계열과
비교한다. 액면분할·무상증자로 수준(level)이 어긋나는 종목은 일간수익률 상관으로
한 번 더 확인한다.

사용:
    python3 krx_short_identify.py <csv폴더> [--apply]
--apply 를 주면 data/krx_short/raw/{코드}_{기간}.csv 로 옮긴다.
"""
import argparse, csv, io, json, os, shutil, sys
import numpy as np
from universe import AUDIT_63_KOSPI, AUDIT_63_KOSDAQ
import FinanceDataReader as fdr

CODES=list(AUDIT_63_KOSPI)+list(AUDIT_63_KOSDAQ)
CACHE="data/krx_short/close_cache.json"

def implied(path):
    raw=open(path,"rb").read().decode("euc-kr",errors="replace")
    out={}
    for r in csv.DictReader(io.StringIO(raw)):
        try:
            out[r["일자"].replace("/","-")]=float(r["금액_시가총액"])/float(r["수량_상장주식수"])
        except Exception:
            pass
    return dict(sorted(out.items()))

def rets(series):
    ks=sorted(series)
    return {b:series[b]/series[a]-1 for a,b in zip(ks,ks[1:]) if series[a]>0 and series[b]>0}

def corr(x,y):
    c=sorted(set(x)&set(y))
    if len(c)<30: return 0.0
    a=np.array([x[d] for d in c]); b=np.array([y[d] for d in c])
    if a.std()==0 or b.std()==0: return 0.0
    return float(np.corrcoef(a,b)[0,1])

def load_cache(start="2024-11-20",end="2026-12-02"):
    cache=json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    for code in CODES:
        if code in cache: continue
        try:
            df=fdr.DataReader(code,start,end)
            cache[code]={str(i.date()):float(v) for i,v in df["Close"].items() if v==v}
        except Exception:
            cache[code]={}
    json.dump(cache,open(CACHE,"w"))
    return cache

def identify(path,cache):
    imp=implied(path); r=rets(imp)
    level=[]; corr_=[]
    for code,series in cache.items():
        common=[d for d in imp if d in series and series[d]>0]
        if len(common)>=20:
            level.append((sum(abs(imp[d]-series[d])/series[d] for d in common)/len(common),code))
        cr=corr(r,rets(series))
        corr_.append((cr,code))
    level.sort(); corr_.sort(reverse=True)
    lv=level[0] if level else (9e9,None)
    cr=corr_[0] if corr_ else (0,None)
    # 수준이 맞으면 그 종목, 아니면(분할 등) 수익률 상관이 0.9 이상일 때만 채택
    if lv[0]<0.02: return lv[1],f"level {lv[0]*100:.2f}%"
    if cr[0]>0.90: return cr[1],f"return-corr {cr[0]:.3f}"
    return None,f"unmatched (best level {lv[0]*100:.1f}% {lv[1]}, best corr {cr[0]:.2f} {cr[1]})"

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("folder"); ap.add_argument("--apply",action="store_true")
    ap.add_argument("--start",default="20241203"); ap.add_argument("--end",default="20261201")
    a=ap.parse_args()
    cache=load_cache()
    for f in sorted(os.listdir(a.folder)):
        if not f.endswith(".csv"): continue
        p=os.path.join(a.folder,f)
        code,why=identify(p,cache)
        print(f"{f:30s} -> {code} ({why})")
        if code and a.apply:
            dst=f"data/krx_short/raw/{code}_{a.start}_{a.end}.csv"
            os.makedirs(os.path.dirname(dst),exist_ok=True)
            shutil.move(p,dst)

if __name__=="__main__":
    main()
