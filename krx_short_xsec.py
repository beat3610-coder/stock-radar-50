"""공매도 잔고의 횡단면(코호트 내 상대) 예측력 검정.

- 매일 60종목을 공매도 잔고비중(지연 적용)으로 줄 세우고, 그 날 이후 10거래일 수익률과의
  순위상관(IC)과 상·하위 분위 스프레드를 측정한다.
- 같은 코호트·같은 날짜의 가격만 쓰므로 시장 방향성은 상쇄된다.
"""
import json, numpy as np, pandas as pd
import krx_short_features as K

panel=K.load_panel()
feat=K.build_features(panel)[["code","date","sb_ratio","sb_ratio_5d_chg","sb_ratio_20d_chg","sb_ratio_z60"]]
panel=panel.sort_values(["code","date"])
panel["fwd10"]=panel.groupby("code").close_implied.shift(-10)/panel.close_implied-1
df=feat.merge(panel[["code","date","fwd10"]],on=["code","date"],how="inner").dropna()

ic=[]
for d,g in df.groupby("date"):
    if len(g)<30: continue
    for col in ["sb_ratio","sb_ratio_5d_chg","sb_ratio_20d_chg","sb_ratio_z60"]:
        ic.append(dict(date=d,col=col,ic=g[col].corr(g.fwd10,method="spearman")))
ic=pd.DataFrame(ic)
out={}
for col,g in ic.groupby("col"):
    m=g.ic.mean(); se=g.ic.std(ddof=1)/np.sqrt(len(g))
    out[col]={"mean_ic":round(float(m),4),"t_stat":round(float(m/se),2) if se else None,
              "hit_neg_pct":round(float((g.ic<0).mean()*100),1),"days":int(len(g))}
# 분위 스프레드: 매일 상위20%/하위20% 평균 fwd10 차이
ls=[]
for d,g in df.groupby("date"):
    if len(g)<30: continue
    q=pd.qcut(g.sb_ratio,5,labels=False)
    top=g.fwd10[q==4].mean(); bot=g.fwd10[q==0].mean()
    if np.isfinite(top) and np.isfinite(bot): ls.append(dict(date=d,spread=top-bot))
ls=pd.DataFrame(ls)
m=ls.spread.mean(); se=ls.spread.std(ddof=1)/np.sqrt(len(ls))
out["quintile_spread_top_minus_bottom"]={"mean_10d_spread_pct":round(float(m*100),3),
    "t_stat":round(float(m/se),2) if se else None,"days":int(len(ls)),
    "cum_spread_pct":round(float((1+ls.spread).prod()-1)*100,2)}
print(json.dumps(out,ensure_ascii=False,indent=2))
json.dump(out,open("data/krx_short/xsec_result.json","w"),ensure_ascii=False,indent=2)
