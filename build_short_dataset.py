"""KRX 공매도 순보유잔고 원본 CSV → tidy 패널.

원본: data/krx_short/raw/{code}_20241203_20261201.csv  (KRX [33001] 개별추이 CSV, euc-kr)
출력: data/krx_short/short_balance_panel.csv
컬럼: code, date, sb_qty(공매도 순보유 잔고수량), listed_shares, sb_amt, mktcap, sb_ratio(%), close_implied
주의: KRX 주석대로 잔고는 T+2 영업일에 공표된다. 여기서는 '기준일' 그대로 저장하고,
      피처 생성 시 shift로 지연을 적용한다(미래 누수 방지).
"""
import csv, io, glob, os
import pandas as pd

rows=[]
for p in sorted(glob.glob('data/krx_short/raw/*.csv')):
    code=os.path.basename(p).split('_')[0]
    raw=open(p,'rb').read().decode('euc-kr',errors='replace')
    for r in csv.DictReader(io.StringIO(raw)):
        try:
            qty=float(r['수량_공매도순보유잔고수량']); sh=float(r['수량_상장주식수'])
            amt=float(r['금액_공매도순보유잔고금액']); mc=float(r['금액_시가총액'])
        except (KeyError,TypeError,ValueError):
            continue
        rows.append(dict(code=code, date=pd.Timestamp(r['일자'].replace('/','-')),
                         sb_qty=qty, listed_shares=sh, sb_amt=amt, mktcap=mc,
                         sb_ratio=(qty/sh*100 if sh else float('nan')),
                         close_implied=(mc/sh if sh else float('nan'))))
df=pd.DataFrame(rows)
df['code']=df['code'].astype(str)
df=df.sort_values(['code','date']).reset_index(drop=True)
os.makedirs('data/krx_short',exist_ok=True)
df.to_csv('data/krx_short/short_balance_panel.csv',index=False)
print(df.shape, df.date.min().date(), df.date.max().date(), df.code.nunique())
print(df.groupby('code').size().describe())
print(df.sb_ratio.describe())
