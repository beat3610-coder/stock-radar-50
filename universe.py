"""STOCK RADAR: 100 largest KOSPI ordinary shares + 100 Nasdaq companies, with 3 fixed ETFs.
Nasdaq cached snapshot reflects the official 2026-12-21 annual reconstitution.
Constituent feeds can fail: caller must show source/fallback and never silently label old data current.
"""
import pandas as pd
import datetime as dt

import sectors

MANDATORY_KR=[("472150","TIGER 배당커버드콜액티브","필수 ETF"),
              ("0262B0","TIGER 200커버드콜액티브","필수 ETF")]
MANDATORY_US=[("SOXL","SOXL","필수 3배 레버리지 ETF")]
# Frozen PR #9 audit benchmark. Captured from the explicitly reviewed
# 2026-11-23 audit list; 015760 replaces the inadvertently substituted
# 096770. Do not rank-refresh this benchmark between audit runs.
AUDIT_63_KOSPI=(
    "005930","000660","402340","373220","207940","009150","105560","005380","068270","032830",
    "028260","055550","000270","034730","086790","006400","012450","012330","329180","034020",
    "035420","316140","000810","138040","011200","066570","005490","033780","010120","015760",
)
AUDIT_63_KOSDAQ=(
    "196170","247540","086520","277810","036930","222800","039030","028300","108490","058470",
    "000250","240810","403870","214450","095340","031980","145020","030530","319660","041510",
    "010170","087010","298380","131290","310210","141080","140410","178320","064760","357780",
)
AUDIT_63_BENCHMARK={
    "KOSPI":AUDIT_63_KOSPI,"KOSDAQ":AUDIT_63_KOSDAQ,
    "TIGER_ETF":tuple(code for code,_,_ in MANDATORY_KR),"SOXL":tuple(code for code,_,_ in MANDATORY_US),
}
assert len(AUDIT_63_KOSPI)==len(set(AUDIT_63_KOSPI))==30
assert len(AUDIT_63_KOSDAQ)==len(set(AUDIT_63_KOSDAQ))==30
# Nasdaq official annual reconstitution announced 2026-12-11, effective 2026-12-21.
# One representative ticker per company: keep existing GOOGL, not GOOG.
NASDAQ_SNAPSHOT_ASOF="2026-12-21"
NASDAQ_SNAPSHOT_SOURCE="https://www.nasdaq.com/press-release/nasdaq-announces-annual-reconstitution-nasdaq-100-indexr-2026-12-12"
NASDAQ_RECONSTITUTION_ADDED={"ANT","GM","HLT","KMB","MDLN"}
NASDAQ_RECONSTITUTION_REMOVED={"ALNY","CRWV","DXCM","MCHP","ODFL"}
NASDAQ_SNAPSHOT="ADBE AMD ABNB ANT GOOGL AMZN AEP AMGN ADI AAPL AMAT APP ARM ASML ALAB ADSK ADP AXON BKR BKNG AVGO CDNS CTAS CSCO CCEP CMCSA CEG CPRT GM COST CRWD CSX DDOG HLT FANG DASH EXC FAST FER FTNT GEHC GILD HONA HON IDXX INTC INTU ISRG KDP KLAC LRCX LIN LITE MAR MRVL MELI META KMB MU MSFT MSTR MDLZ MPWR MNST NBIS NFLX NVDA NXPI ORLY MDLN PCAR PLTR PANW PAYX PYPL PDD PEP QCOM REGN RKLB ROP ROST SNDK STX SHOP SPCX SBUX SNPS TMUS TTWO TER TSLA TXN TRI VRTX WMT WDC WDAY XEL MRNA".split()
assert len(NASDAQ_SNAPSHOT)==100 and len(set(NASDAQ_SNAPSHOT))==100
assert NASDAQ_RECONSTITUTION_ADDED <= set(NASDAQ_SNAPSHOT) and not NASDAQ_RECONSTITUTION_REMOVED.intersection(NASDAQ_SNAPSHOT)
SNAPSHOT_DATE=NASDAQ_SNAPSHOT_ASOF
# Keep no stale old watchlist shortcuts - all included stocks have a provenance.
def kospi_top100():
    import FinanceDataReader as fdr
    attempts=[]
    for market in ("KOSPI","KRX"):
        try:
            df=fdr.StockListing(market)
            df.columns=[str(c).strip() for c in df.columns]
            cap=next((c for c in df if c.lower() in ("marcap","marketcap","market_cap","marketcapitalization")),None)
            ticker=next((c for c in df if c.lower() in ("code","symbol","ticker")),None)
            name=next((c for c in df if c.lower() in ("name","company")),None)
            if not all((cap,ticker,name)):raise ValueError(f"열 누락: {list(df.columns)}")
            if market=="KRX":
                market_col=next((c for c in df if c.lower() in ("market","marketid")),None)
                if not market_col:raise ValueError("KRX 시장구분 열 없음")
                df=df[df[market_col].astype(str).str.upper().isin(("KOSPI","STK"))]
            df[cap]=pd.to_numeric(df[cap],errors="coerce")
            df[ticker]=df[ticker].astype(str).str.strip().str.zfill(6)
            # Ordinary company stocks only; remove preferred shares (last 1/5/7/9), ETFs and SPACs.
            df=df[df[ticker].str.fullmatch(r"\d{6}") & df[cap].gt(0)]
            df=df[~df[name].astype(str).str.contains("스팩|SPAC|ETF|ETN|우선주",case=False,na=False)]
            df=df[~df[name].astype(str).str.contains(r"우$|우B$|우C$|우\\d|우선",regex=True,na=False)]
            df=df.sort_values(cap,ascending=False).drop_duplicates(ticker)
            # Join on actual six-digit ticker; KRX official market sectors are primary.
            def norm_code(value):
                return str(value).strip().split(".")[0].zfill(6)
            industry_lookup={}
            sources=[]
            problems=[]
            # pykrx classifies each KOSPI ticker by 업종명 (actual KRX market group).
            try:
                from pykrx import stock as krx
                for back in (0,1,3,5,8):
                    day=(dt.date.today()-dt.timedelta(days=back)).strftime("%Y%m%d")
                    try:
                        meta=krx.get_market_sector_classifications(day,"KOSPI")
                        if meta is None or meta.empty or "업종명" not in meta.columns:
                            continue
                        for code,value in meta["업종명"].items():
                            if pd.notna(value) and str(value).strip():
                                industry_lookup[norm_code(code)]=str(value).strip()
                        if industry_lookup:
                            sources.append(f"KRX 업종분류 {day}")
                            break
                    except Exception as exc:
                        problems.append(f"KRX {day}: {str(exc)[:75]}")
            except Exception as exc:
                problems.append(f"pykrx: {str(exc)[:90]}")
            # KIND public corporation-list HTML is an HTTPS fallback when old
            # KRX/FDR HTTP bootstrap endpoints return non-JSON or are blocked.
            try:
                import requests
                from io import StringIO
                url="https://kind.krx.co.kr/corpgeneral/corpList.do"
                resp=requests.get(url,params={"method":"download","searchType":"13"},
                                  headers={"User-Agent":"Mozilla/5.0"},timeout=12)
                resp.raise_for_status()
                resp.encoding=resp.apparent_encoding
                tables=pd.read_html(StringIO(resp.text))
                for kind_df in tables:
                    kind_df.columns=[str(k).strip() for k in kind_df.columns]
                    kk=next((k for k in kind_df if k in ("종목코드","종목 코드","단축코드")),None)
                    sk=next((k for k in kind_df if k in ("업종","업종명")),None)
                    if kk and sk:
                        before=len(industry_lookup)
                        for code,value in zip(kind_df[kk],kind_df[sk]):
                            value=str(value).strip()
                            if value.lower() not in ("","nan","none","-","0"):
                                industry_lookup.setdefault(norm_code(code),value)
                        if len(industry_lookup)>before:
                            sources.append("KIND 상장법인 업종목록(HTTPS)")
                        break
            except Exception as exc:
                problems.append(f"KIND: {str(exc)[:85]}")
            # FDR description lists use Sector; supplement missing codes only.
            for desc_market in ("KOSPI-DESC","KRX-DESC"):
                if sum(norm_code(code) in industry_lookup for code in df.head(100)[ticker])==100:
                    break
                try:
                    meta=fdr.StockListing(desc_market)
                    meta.columns=[str(key).strip() for key in meta.columns]
                    code_col=next((key for key in meta if key.lower() in
                                   ("code","symbol","ticker","종목코드","단축코드")),None)
                    sector_col=next((key for key in meta if key.lower() in
                                     ("sector","industry","업종","업종명","업종분류","sectorname","industryname")),None)
                    if not code_col or not sector_col:
                        problems.append(f"{desc_market} columns: {list(meta.columns)[:12]}")
                        continue
                    before=len(industry_lookup)
                    for code,value in zip(meta[code_col],meta[sector_col]):
                        value=str(value).strip()
                        if value.lower() not in ("","nan","none","-","0"):
                            industry_lookup.setdefault(norm_code(code),value)
                    if len(industry_lookup)>before:sources.append(desc_market)
                except Exception as exc:
                    problems.append(f"{desc_market}: {str(exc)[:75]}")
            original_sector=next((key for key in df if key.lower() in
                                  ("sector","industry","업종","업종명")),None)
            def industry_for(row):
                code=norm_code(row[ticker])
                value=industry_lookup.get(code)
                if value is None and original_sector:
                    value=row[original_sector]
                if pd.isna(value) or str(value).strip().lower() in ("","nan","none","-","0"):
                    return "업종 확인 불가"
                return str(value).strip()
            rows=[(str(row[ticker]),str(row[name]),industry_for(row)) for _,row in df.head(100).iterrows()]
            if len(rows)!=100:raise ValueError(f"코스피 종목 부족: {len(rows)}/100")
            covered=sum(s!="업종 확인 불가" for _,_,s in rows)
            return rows,f"FinanceDataReader {market} 시총순 / 업종 {' + '.join(sources) if sources else '조회 실패'} {covered}/100 확인 / {dt.date.today().isoformat()}" + ((" / 업종 조회 문제: "+"; ".join(problems[:2])) if covered<100 else "")
        except Exception as e:attempts.append(f"{market}: {str(e)[:170]}")
    raise RuntimeError("코스피 100종목 구성을 가져오지 못했습니다. "+" | ".join(attempts))

def kosdaq_top100():
    """KOSDAQ common shares ranked by observed market capitalization; fail closed."""
    import FinanceDataReader as fdr
    errors=[]
    for market in ("KOSDAQ","KRX"):
        try:
            df=fdr.StockListing(market).copy()
            df.columns=[str(v).strip() for v in df.columns]
            def column(names):
                return next((v for v in df if v.lower().replace("_","") in names),None)
            code=column(("code","symbol","ticker"))
            name=column(("name","company"))
            cap=column(("marcap","marketcap","marketcapitalization"))
            if not all((code,name,cap)):
                raise ValueError("시총/종목코드/종목명 열 누락: "+str(list(df.columns)))
            if market=="KRX":
                market_col=column(("market","marketid"))
                if market_col is None:raise ValueError("시장 구분 열 누락")
                df=df[df[market_col].astype(str).str.upper().isin(("KOSDAQ","KSQ"))]
            df[code]=df[code].astype(str).str.strip().str.zfill(6)
            df[cap]=pd.to_numeric(df[cap].astype(str).str.replace(",","",regex=False),errors="coerce")
            df=df[df[code].str.fullmatch(r"\d{6}") & df[cap].gt(0)]
            names=df[name].astype(str)
            df=df[~names.str.contains(r"스팩|SPAC|ETF|ETN|우선주|우$",case=False,regex=True,na=False)]
            # Do not infer share class from ticker last digit: ordinary KOSDAQ tickers may end in 1/5/7/9.
            df=df.sort_values(cap,ascending=False).drop_duplicates(code)
            sector_col=column(("sector","industry","업종","업종명"))
            def normal_code(value):
                return str(value).strip().split(".")[0].zfill(6)
            valid_codes={normal_code(v) for v in df.head(100)[code]}
            sectors={}
            sources=[]
            def add_sectors(frame,code_name,sector_name):
                added=0
                for ticker_value,sector_value in zip(frame[code_name],frame[sector_name]):
                    ticker_value=normal_code(ticker_value)
                    if (ticker_value in valid_codes and pd.notna(sector_value)
                        and str(sector_value).strip().lower() not in ("","nan","none","-","0")
                        and ticker_value not in sectors):
                        sectors[ticker_value]=str(sector_value).strip()
                        added+=1
                return added
            if sector_col:
                if add_sectors(df.head(100),code,sector_col):
                    sources.append("FDR 업종")
            # KIND provides a public corporate-sector table even when KRX/pykrx
            # JSON sector endpoints reject requests. Try this before pykrx.
            if len(sectors)<100:
                try:
                    import requests
                    from io import StringIO
                    resp=requests.get("https://kind.krx.co.kr/corpgeneral/corpList.do",
                                      params={"method":"download","searchType":"13"},
                                      headers={"User-Agent":"Mozilla/5.0"},timeout=12)
                    resp.raise_for_status()
                    resp.encoding=resp.apparent_encoding
                    for meta in pd.read_html(StringIO(resp.text)):
                        meta.columns=[str(v).strip() for v in meta.columns]
                        kind_code=next((v for v in meta if v in ("종목코드","종목 코드","단축코드")),None)
                        kind_sector=next((v for v in meta if v in ("업종","업종명")),None)
                        if kind_code and kind_sector:
                            if add_sectors(meta,kind_code,kind_sector):
                                sources.append("KIND 업종목록")
                            break
                except Exception:
                    pass
            if len(sectors)<100:
                for market_desc in ("KOSDAQ-DESC","KRX-DESC"):
                    try:
                        meta=fdr.StockListing(market_desc)
                        meta.columns=[str(v).strip() for v in meta.columns]
                        desc_code=next((v for v in meta if v.lower().replace("_","") in
                                        ("code","symbol","ticker","종목코드","단축코드")),None)
                        desc_sector=next((v for v in meta if v.lower().replace("_","") in
                                          ("sector","industry","업종","업종명","sectorname","industryname")),None)
                        if desc_code and desc_sector and add_sectors(meta,desc_code,desc_sector):
                            sources.append(market_desc)
                        if len(sectors)>=100:break
                    except Exception:
                        continue
            # Last resort: a single latest-session KRX sector attempt. Repeated
            # blocked JSON requests previously caused noisy errors and long waits.
            if len(sectors)<100:
                try:
                    from pykrx import stock as krx
                    day=(dt.date.today()-dt.timedelta(days=1)).strftime("%Y%m%d")
                    meta=krx.get_market_sector_classifications(day,"KOSDAQ")
                    if meta is not None and not meta.empty and "업종명" in meta:
                        meta=meta.reset_index()
                        if add_sectors(meta,meta.columns[0],"업종명"):
                            sources.append(f"KRX {day}")
                except Exception:
                    pass
            rows=[(str(r[code]),str(r[name]),sectors.get(str(r[code]),"업종 확인 불가"))
                  for _,r in df.head(100).iterrows()]
            if len(rows)!=100:raise ValueError(f"종목 수 부족: {len(rows)}")
            covered=sum(s!="업종 확인 불가" for _,_,s in rows)
            return rows,(f"FinanceDataReader {market} 코스닥 시총순 / {dt.date.today().isoformat()}"
                         f" / 업종 {covered}/100 확인 ({', '.join(sources) if sources else '조회 불가'})")
        except Exception as exc:
            errors.append(f"{market}: {str(exc)[:140]}")
    raise RuntimeError("코스닥 상위 100개 조회 실패: "+" | ".join(errors))


def nasdaq_top100():
    # Use independently dated index list rather than top 100 Nasdaq exchange shares.
    try:
        import requests
        from io import StringIO
        url="https://en.wikipedia.org/wiki/List_of_NASDAQ-100_companies"
        resp=requests.get(url,headers={"User-Agent":"StockRadar50/1.0 (public educational tool)"},timeout=12)
        resp.raise_for_status()
        tables=pd.read_html(StringIO(resp.text))
        candidates=[]
        for t in tables:
            t.columns=[str(x).strip().lower() for x in t.columns]
            col=next((x for x in t.columns if "ticker" in x),None)
            if col and len(t)>=95:
                cols=list(t.columns)
                company=next((x for x in cols if "company" in x),None)
                sector=next((x for x in cols if "industry" in x),None)
                for _,r in t.iterrows():
                    code=str(r[col]).strip().upper().replace(".","-")
                    if code=="GOOG":continue  # Same underlying Alphabet company as GOOGL
                    if code.isalnum() and len(code)<=6:
                        candidates.append((code,str(r[company]) if company else code,str(r[sector]) if sector else "Nasdaq-100"))
                if len(candidates)==100 and len(set(x[0] for x in candidates))==100:
                    codes={r[0] for r in candidates}
                    if str(dt.date.today())>=NASDAQ_SNAPSHOT_ASOF and (not NASDAQ_RECONSTITUTION_ADDED<=codes or NASDAQ_RECONSTITUTION_REMOVED & codes):
                        raise ValueError("2026-12-21 공식 정기변경 미반영")
                    return candidates,f"Wikipedia Nasdaq-100 구성 목록 / 조회일 {dt.date.today()} (공식 12/21 정기변경 반영 대조)"
        raise ValueError(f"공개 표의 100기업 수 검증 실패: {len(candidates)}")
    except Exception as e:
        rows=[(code,code,"Nasdaq-100") for code in NASDAQ_SNAPSHOT]
        return rows,f"{NASDAQ_SNAPSHOT_ASOF} 공식 정기변경 반영 Nasdaq-100 저장 목록 (100사, Alphabet GOOGL 1종; 구성 자동갱신 실패: {str(e)[:90]})"


def sort_nasdaq_by_market_cap(rows):
    """Sort Nasdaq-100 company universe by observed NASDAQ stock market caps."""
    import FinanceDataReader as fdr
    df=fdr.StockListing("NASDAQ")
    df.columns=[str(k).strip() for k in df.columns]
    symbol=next((k for k in df if k.lower() in ("symbol","code","ticker")),None)
    cap=next((k for k in df if k.lower().replace(" ","").replace("_","") in ("marcap","marketcap","marketcapitalization")),None)
    if not symbol or not cap:
        raise ValueError(f"NASDAQ 시가총액 열 누락: {list(df.columns)}")
    df[symbol]=df[symbol].astype(str).str.upper().str.strip().str.replace(".","-",regex=False)
    df[cap]=pd.to_numeric(df[cap].astype(str).str.replace(",","",regex=False).str.replace("$","",regex=False),errors="coerce")
    caps=df.loc[df[cap].gt(0)].groupby(symbol)[cap].max()
    known=sum(ticker in caps.index for ticker,_,_ in rows)
    if known<80:raise ValueError(f"시총 데이터는 {known}/{len(rows)}개만 확인됩니다")
    ranked=sorted(rows,key=lambda x:(-float(caps.get(x[0],0)),x[0]))
    return ranked,f"NASDAQ 시총순 {known}/{len(rows)}개 확인 / 조회일 {dt.date.today().isoformat()} (미확인 종목 후순위)"

def get_universe(include_us=True):
    kr_error=None
    try:
        from naver_api_universe import naver_api_top100
        kr,kr_source=naver_api_top100("KR")
    except Exception as api_exc:
        try:
            kr,kr_source=kospi_top100()
            kr_source+=" / Naver API 오류: "+str(api_exc)[:85]
        except Exception as e:
            kr_error=str(e)
            try:
                from naver_universe import naver_top100
                kr,kr_source=naver_top100("KR")
                kr_source+=" / API 오류: "+str(api_exc)[:85]
                kr_error=None
            except Exception as legacy_exc:
                kr=[];kr_source="시총 상위 100종목 조회 실패 (Naver API/FDR/HTML)"
                kr_error=kr_error+" | Naver API: "+str(api_exc)+" | HTML: "+str(legacy_exc)
    kq_error=None
    try:
        from naver_api_universe import naver_api_top100
        kq,kq_source=naver_api_top100("KQ")
    except Exception as api_exc:
        try:
            kq,kq_source=kosdaq_top100()
            kq_source+=" / Naver API 오류: "+str(api_exc)[:85]
        except Exception as e:
            kq_error=str(e)
            try:
                from naver_universe import naver_top100
                kq,kq_source=naver_top100("KQ")
                kq_source+=" / API 오류: "+str(api_exc)[:85]
                kq_error=None
            except Exception as legacy_exc:
                kq=[];kq_source="코스닥 상위 100종목 조회 실패 (Naver API/FDR/HTML)"
                kq_error=kq_error+" | Naver API: "+str(api_exc)+" | HTML: "+str(legacy_exc)
    us=[];us_source="미국 일반주식 제외 (SOXL만 별도 추적)";us_cap_sorted=False
    if include_us:
        us,us_source=nasdaq_top100()
        # Keep the validated Nasdaq-100 constituent order. FDR's full NASDAQ
        # listing performs a thousands-symbol scrape and can stall this audit;
        # it is unnecessary when the requested sample is the 100 constituents.
    # 업종: 종목 구성 1순위(네이버 API)에는 업종이 없으므로, 네이버 증권 업종분류
    # 스냅샷(data/kr_sectors.json) → 실시간 네이버 조회 순으로 채운다. 추측 금지.
    kr, kr_sector_note = sectors.enrich_rows(kr)
    kr_source += kr_sector_note
    kq, kq_sector_note = sectors.enrich_rows(kq)
    kq_source += kq_sector_note
    kr_codes={code for code,_,_ in kr}
    us_codes={code for code,_,_ in us}
    # In the event a mandatory instrument qualifies for the index, do not duplicate.
    kr.extend([x for x in MANDATORY_KR if x[0] not in kr_codes])
    us.extend([x for x in MANDATORY_US if x[0] not in us_codes])
    return {
      "KR":[(c,n,"KR",s) for c,n,s in kr],
      "KQ":[(c,n,"KQ",s) for c,n,s in kq],
      "US":[(c,n,"US",s) for c,n,s in us],
      "KR_source":kr_source,"KQ_source":kq_source,"US_source":us_source,
      "KR_error":kr_error,"KQ_error":kq_error,
      "KR_index_count":len(kr_codes),"KQ_index_count":len(kq),"US_index_count":len(us_codes),
      "US_cap_sorted":us_cap_sorted
    }
