"""공매도 잔고 피처 생성 (미래 누수 방지 포함).

KRX 안내: 순보유잔고는 보고의무 발생일(T)로부터 T+2 영업일까지 보고되어
'당일 기준 2영업일 전'까지의 값만 확인 가능하다. 따라서 신호일 t에서 쓸 수 있는
마지막 잔고는 t-2영업일 값이며, 여기서는 안전하게 t-3영업일 값까지 지연한다
(LAG_SESSIONS=3).
"""
import numpy as np, pandas as pd
LAG_SESSIONS=3

def load_panel(path='data/krx_short/short_balance_panel.csv'):
    df=pd.read_csv(path,parse_dates=['date'],dtype={'code':str})
    df['code']=df['code'].str.zfill(6)
    return df

def build_features(panel, lag=LAG_SESSIONS):
    """종목별 일별 공매도 피처. index=(code,date)."""
    out=[]
    for code,g in panel.groupby('code'):
        g=g.sort_values('date').reset_index(drop=True)
        s=g.set_index('date')
        # t 시점에 알 수 있는 잔고: lag 세션 전 값 (T+2 공표 지연 반영)
        ratio=s.sb_ratio.shift(lag)
        qty=s.sb_qty.shift(lag)
        f=pd.DataFrame(index=s.index)
        f['code']=code
        f['sb_ratio']=ratio
        f['sb_ratio_5d_chg']=ratio-ratio.shift(5)
        f['sb_ratio_20d_chg']=ratio-ratio.shift(20)
        base=ratio.rolling(60,min_periods=40)
        f['sb_ratio_z60']=(ratio-base.mean())/base.std(ddof=0).replace(0,np.nan)
        f['sb_ratio_pct60']=base.rank(pct=True)
        # 잔고 수량 자체의 변화율(주식수 변동 영향 제거)
        f['sb_qty_5d_chg']=qty/qty.shift(5)-1
        f['sb_qty_20d_chg']=qty/qty.shift(20)-1
        # 스퀴즈 셋업: 잔고 비중이 높고(z>1) 최근 5일 감소(숏커버링)
        f['sb_squeeze']=((f.sb_ratio_z60>1.0)&(f.sb_ratio_5d_chg<0)).astype(float)
        out.append(f)
    res=pd.concat(out).reset_index()
    res.columns=['date','code']+[c for c in res.columns if c not in ('date','code')]
    return res
