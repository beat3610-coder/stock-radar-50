import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import time
import pandas as pd
from engine import normalize

PRICE_CACHE = Path(os.environ.get("STOCK_RADAR_PRICE_CACHE", ".cache/stock-radar/prices"))
RETRY_DELAYS = (0.5, 1.0)

class HistoricalFlowError(RuntimeError):
    def __init__(self,message,diagnostics):
        super().__init__(message)
        self.diagnostics=diagnostics

def _cache_path(code, market, start):
    key=hashlib.sha256(f"{market}:{code}:{start}".encode()).hexdigest()[:24]
    return PRICE_CACHE/f"{key}.csv"

def _read_cached(path, min_bars, max_age_days, expected_last=None):
    if not path.exists():return None
    try:
        frame=_normalize_for_session(pd.read_csv(path,index_col=0,parse_dates=True), expected_last)
        last=pd.Timestamp(frame.index[-1]).date()
        age=(dt.date.today()-last).days
        if len(frame)<min_bars or age<0 or age>max_age_days:return None
        return frame
    except Exception:
        return None

def _write_cached(path, frame, *, provider=None, symbol=None, full_date=None):
    """Keep price data and provenance together; a missing/mismatched hash forces a full fetch."""
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    meta=path.with_suffix(".json")
    frame.to_csv(tmp,index_label="Date")
    digest=hashlib.sha256(tmp.read_bytes()).hexdigest()
    tmp.replace(path)
    if provider and symbol:
        marker=meta.with_suffix(".meta.tmp")
        marker.write_text(json.dumps({"schema":1,"provider":provider,"symbol":symbol,
            "full_date":full_date or str(pd.Timestamp(frame.index[-1]).date()),"sha256":digest}),encoding="utf-8")
        marker.replace(meta)
    else:
        meta.unlink(missing_ok=True)

def _verified_price_cache(path, min_bars):
    try:
        meta=json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if meta.get("schema")!=1 or meta.get("provider") not in ("fdr","yahoo"):
            return None,None
        if not meta.get("symbol") or hashlib.sha256(path.read_bytes()).hexdigest()!=meta.get("sha256"):
            return None,None
        frame=_read_cached(path,min_bars,14)
        return (frame,meta) if frame is not None else (None,None)
    except Exception:
        return None,None

def _date_index(frame):
    out=frame.copy()
    out.index=pd.DatetimeIndex([pd.Timestamp(v).date() for v in frame.index])
    if out.index.has_duplicates:
        raise ValueError("duplicate trading date")
    return out.sort_index()

def _merge_daily_increment(cached, updated, expected_last, market):
    """Do not mix sources or append an unverified candle. The caller checks provider identity."""
    import math
    from market_sessions import _calendar
    old,new=_date_index(cached),_date_index(updated)
    last=old.index[-1]
    target=pd.Timestamp(expected_last)
    if new.empty or new.index[-1]!=target or target<=last or new.index[0]>last:
        raise ValueError("missing expected candle or overlap")
    old_overlap=old.loc[new.index[0]:last]
    new_overlap=new.loc[:last]
    if len(old_overlap)<5 or not old_overlap.index.equals(new_overlap.index):
        raise ValueError("incomplete overlap")
    for field in ("Open","High","Low","Close","Volume"):
        for a,b in zip(old_overlap[field],new_overlap[field]):
            if field=="Volume":
                same=float(a)==float(b)
            else:
                same=math.isclose(float(a),float(b),rel_tol=1e-7,abs_tol=1e-5)
            if not same:
                raise ValueError("historical OHLCV revision or split")
    name="XNYS" if market=="US" else "XKRX"
    calendar=_calendar(name,target.year)
    expected=pd.DatetimeIndex([pd.Timestamp(v).date() for v in calendar.sessions_in_range(str((last+pd.Timedelta(days=1)).date()),str(target.date()))])
    if not new.loc[new.index>last].index.equals(expected):
        raise ValueError("a newly closed trading session is missing")
    merged=pd.concat([old.loc[old.index<new.index[0]],new])
    return _normalize_for_session(merged,expected_last)

def _incremental_prices(path,code,market,required,expected_last):
    """Keep full existing history and download only a short overlap plus new closed sessions."""
    if not expected_last:
        return None
    cached,meta=_verified_price_cache(path,required)
    if cached is None:
        return None
    try:
        last=str(pd.Timestamp(cached.index[-1]).date())
        if last==expected_last:
            return cached,f"{meta['provider']} {meta['symbol']} validated same-session cache ({len(cached)} bars; through {last})"
        if last>expected_last:
            return None
        target=pd.Timestamp(expected_last)
        # Periodic, staggered full revisit catches earlier historical revisions outside overlap.
        due_days=28+(int(hashlib.sha256(code.encode()).hexdigest()[:2],16)%28)
        if (target-pd.Timestamp(meta["full_date"])).days>=due_days:
            return None
        overlap=(pd.Timestamp(last)-pd.Timedelta(days=20)).date().isoformat()
        provider,symbol=meta["provider"],meta["symbol"]
        if provider=="fdr":
            import FinanceDataReader as fdr
            updated=fdr.DataReader(symbol,overlap)
        else:
            import yfinance as yf
            updated=yf.download(symbol,start=overlap,interval="1d",auto_adjust=False,
                                progress=False,threads=False,timeout=20)
            if market=="US":
                updated,_=_recover_yahoo_close(updated,symbol,expected_last)
        updated=_normalize_for_session(updated,expected_last)
        merged=_merge_daily_increment(cached,updated,expected_last,market)
        if len(merged)<required:
            return None
        _write_cached(path,merged,provider=provider,symbol=symbol,full_date=meta["full_date"])
        return merged,f"{provider} {symbol} incremental ({len(merged)} bars; through {expected_last})"
    except Exception:
        # No unverified/stale data is returned to the live scanner; normal full retrieval follows.
        return None

def _normalize_for_session(data, expected_last=None):
    """For live close scans only, exclude unfinished market sessions by explicit reference date.
    An invalid *expected* candle is never replaced with older data.
    """
    if expected_last is not None:
        if data is None or data.empty:
            raise ValueError("no close data")
        expected=str(pd.Timestamp(expected_last).date())
        data=data.loc[[str(pd.Timestamp(i).date()) <= expected for i in data.index]]
        frame=normalize(data)
        if str(pd.Timestamp(frame.index[-1]).date()) != expected:
            raise ValueError(f"expected closed session {expected} missing")
        return frame
    return normalize(data)


def _recover_yahoo_close(data, ticker, expected_last, quote_fetcher=None):
    """Recover only a missing close from the SAME vendor's final regular-session quote.
    Require exact session, close timestamp, USD, matching O/H/L/volume, and a valid price.
    Never overwrite an existing close or use a previous-day/intraday quote.
    """
    if not expected_last or data is None or data.empty:
        return data,False
    frame=data.copy()
    if isinstance(frame.columns,pd.MultiIndex):
        frame.columns=frame.columns.get_level_values(0)
    frame.columns=[str(c).title() for c in frame.columns]
    if not all(c in frame.columns for c in ("Open","High","Low","Close","Volume")):
        return data,False
    rows=[i for i in frame.index if str(pd.Timestamp(i).date())==expected_last]
    if len(rows)!=1 or pd.notna(frame.loc[rows[0],"Close"]):
        return data,False
    raw=frame.loc[rows[0]]
    try:
        import math
        from market_sessions import _calendar
        if quote_fetcher is None:
            import yfinance as yf
            quote_fetcher=lambda t:yf.Ticker(t).get_info()
        q=quote_fetcher(ticker)
        if q.get("currency")!="USD" or q.get("marketState") not in ("PRE","PREPRE","POST","POSTPOST","CLOSED"):
            return data,False
        stamp=pd.Timestamp(q["regularMarketTime"],unit="s",tz="UTC")
        ny=stamp.tz_convert("America/New_York")
        if str(ny.date())!=expected_last:
            return data,False
        close_time=_calendar("XNYS",ny.year).session_close(expected_last)
        if stamp<close_time or stamp>close_time+pd.Timedelta(minutes=20):
            return data,False
        for field,key in (("Open","regularMarketOpen"),("High","regularMarketDayHigh"),
                          ("Low","regularMarketDayLow"),("Volume","regularMarketVolume")):
            a,b=float(raw[field]),float(q[key])
            if not math.isfinite(a) or not math.isfinite(b):
                return data,False
            if field=="Volume":
                if a!=b or a<0:return data,False
            elif a<=0 or b<=0 or abs(a-b)>max(0.001,abs(a)*0.0005):
                return data,False
        price=float(q["regularMarketPrice"])
        if not math.isfinite(price) or not float(raw.Low)*0.999<=price<=float(raw.High)*1.001:
            return data,False
        frame.loc[rows[0],"Close"]=price
        return frame,True
    except Exception:
        return data,False

def get_prices(code, market, *, start_date=None, min_bars=None, expected_last=None):
    """Live default stays compact; research may ask for longer raw OHLCV history.

    The provider may return less history than requested; caller must inspect
    the actual first/last dates and observations rather than assume coverage.
    """
    start=(dt.date.today()-dt.timedelta(days=850)).isoformat() if start_date is None else str(pd.Timestamp(start_date).date())
    required_bars=(250 if start_date is not None else 50) if min_bars is None else int(min_bars)
    cache_path=_cache_path(code,market,start)
    increment=_incremental_prices(cache_path,code,market,required_bars,expected_last)
    if increment is not None:return increment
    cached=_read_cached(cache_path,required_bars,14) if expected_last is None else None
    if cached is not None:
        return cached,f"validated local OHLCV cache ({len(cached)} bars; through {cached.index[-1].date()})"
    # A validated cache fetched from an earlier start date contains every bar
    # needed by a later audit window. Reuse it instead of forcing a duplicate
    # provider download under a different cache key.
    if start_date is not None and expected_last is None:
        for prior_start in ("2006-01-01","2010-01-01","2016-01-01"):
            if prior_start>=start:continue
            prior_path=_cache_path(code,market,prior_start)
            prior=_read_cached(prior_path,required_bars,14,expected_last)
            if prior is not None:
                prior=prior.loc[pd.Timestamp(start):]
                if len(prior)>=required_bars:
                    _write_cached(cache_path,prior)
                    return prior,f"validated reused OHLCV cache from {prior_start} ({len(prior)} bars; through {prior.index[-1].date()})"
    failures=[]
    try:
        import FinanceDataReader as fdr
        candidates=[f"NAVER:{code}",code] if market in ("KR","KQ") else [f"STOOQ:{code}",code]
        for symbol in candidates:
            for attempt in range(1,len(RETRY_DELAYS)+2):
                try:
                    frame=_normalize_for_session(fdr.DataReader(symbol,start),expected_last)
                    if len(frame)<required_bars:raise ValueError(f"history too short: {len(frame)}<{required_bars}")
                    _write_cached(cache_path,frame,provider="fdr",symbol=symbol)
                    return frame,f"FinanceDataReader {symbol} ({len(frame)} bars)"
                except Exception as e:
                    failures.append(f"{symbol} try {attempt}: {str(e)[:95]}")
                    if attempt<=len(RETRY_DELAYS):time.sleep(RETRY_DELAYS[attempt-1])
    except Exception as e:
        failures.append(f"FinanceDataReader unavailable: {str(e)[:95]}")
    try:
        import yfinance as yf
        suffix=".KQ" if market=="KQ" else ".KS"
        ticker=code if market=="US" else code+suffix
        for attempt in range(1,len(RETRY_DELAYS)+2):
            try:
                data=yf.download(ticker,period="2y" if start_date is None else None,
                                 start=start if start_date is not None else None,
                                 interval="1d",auto_adjust=False,progress=False,
                                 threads=False,timeout=20)
                repaired=False
                if market=="US" and expected_last:
                    data,repaired=_recover_yahoo_close(data,ticker,expected_last)
                frame=_normalize_for_session(data,expected_last)
                if len(frame)<required_bars:raise ValueError(f"history too short: {len(frame)}<{required_bars}")
                _write_cached(cache_path,frame,provider="yahoo",symbol=ticker)
                note=" + same-session final regular quote (OHLCV verified)" if repaired else ""
                return frame,f"Yahoo {ticker} ({len(frame)} bars){note}"
            except Exception as e:
                failures.append(f"Yahoo {ticker} try {attempt}: {str(e)[:95]}")
                if attempt<=len(RETRY_DELAYS):time.sleep(RETRY_DELAYS[attempt-1])
    except Exception as e:
        failures.append(f"Yahoo unavailable: {str(e)[:95]}")
    # A stale complete cache can still support fixed historical windows, but its
    # as-of date is returned explicitly so callers can reject incomplete windows.
    try:
        if expected_last is not None:raise ValueError("live close scan cannot reuse an unverified cached candle")
        frame=_normalize_for_session(pd.read_csv(cache_path,index_col=0,parse_dates=True),expected_last)
        if len(frame)>=required_bars:
            return frame,f"stale historical cache ({len(frame)} bars; through {frame.index[-1].date()})"
    except Exception:pass
    raise RuntimeError(" | ".join(failures))

def get_historical_prices(code,market,*,start_date="2006-01-01",min_bars=250,expected_last=None):
    """Explicit research-only historical fetch, never a silent 850-day cap."""
    return get_prices(code,market,start_date=start_date,min_bars=min_bars,expected_last=expected_last)


MARKET_SERIES={
    # FinanceDataReader symbols are preferred; Yahoo symbols are explicit fallback.
    "KOSPI":{"fdr":"KS11","yahoo":"^KS11"},
    "KOSDAQ":{"fdr":"KQ11","yahoo":"^KQ11"},
    "SP500":{"fdr":"US500","yahoo":"^GSPC"},
    "SOX":{"fdr":"^SOX","yahoo":"^SOX"},
    # NASDAQ-100 ETF: the regime index for the US equity cohort (SOX stays the
    # reference for the 3x semiconductor product).
    "QQQ":{"fdr":"QQQ","yahoo":"QQQ"},
    "VIX":{"fdr":"^VIX","yahoo":"^VIX"},
    "USDKRW":{"fdr":"USD/KRW","yahoo":"KRW=X"},
}

def _normalize_market_close(data):
    """Normalize index/FX series without applying stock-candle OHLC checks."""
    if data is None or data.empty:raise ValueError("market-series response is empty")
    frame=data.copy()
    if isinstance(frame.columns,pd.MultiIndex):frame.columns=frame.columns.get_level_values(0)
    frame.columns=[str(c).strip().title() for c in frame.columns]
    close_key=next((k for k in ("Close","Adj Close","Value") if k in frame.columns),None)
    if close_key is None:
        if frame.shape[1]==1:close_key=frame.columns[0]
        else:raise ValueError(f"market-series Close column missing: {list(frame.columns)}")
    close=pd.to_numeric(frame[close_key],errors="coerce").dropna()
    close=close[close>0]
    close=close.loc[~close.index.duplicated(keep="last")].sort_index()
    if len(close)<2:raise ValueError(f"market-series close history too short: {len(close)}")
    return pd.DataFrame({"Close":close})

def _market_target(frame, expected):
    if expected:
        frame=frame.loc[[str(pd.Timestamp(i).date())<=expected for i in frame.index]]
        if frame.empty or str(pd.Timestamp(frame.index[-1]).date())!=expected:
            raise ValueError(f"market close {expected} missing")
    return frame

def _read_market_cache(path, start_date):
    try:
        meta=json.loads(path.with_suffix(".source.json").read_text(encoding="utf-8"))
        if (meta.get("schema")!=2 or not meta.get("source")
                or hashlib.sha256(path.read_bytes()).hexdigest()!=meta.get("sha256")):
            return None,None
        frame=_date_index(_normalize_market_close(pd.read_csv(path,index_col=0,parse_dates=True)))
        # The request may begin on a holiday; allow a short interval until the
        # first actual session, not a silently truncated ten-year series.
        if frame.index[0]>pd.Timestamp(start_date)+pd.Timedelta(days=10):
            return None,None
        if (frame.index[-1]-pd.Timestamp(start_date)).days>400 and len(frame)<200:
            return None,None
        if str(frame.index[-1].date())!=meta.get("through"):
            return None,None
        return frame,meta
    except Exception:
        return None,None

def _save_market_cache(path, frame, source, full_date):
    tmp=path.with_suffix(".tmp")
    frame.to_csv(tmp,index_label="Date")
    digest=hashlib.sha256(tmp.read_bytes()).hexdigest()
    tmp.replace(path)
    meta=path.with_suffix(".source.json")
    tmp=meta.with_suffix(".tmp")
    tmp.write_text(json.dumps({"schema":2,"source":source,"sha256":digest,
        "through":str(pd.Timestamp(frame.index[-1]).date()),"full_date":full_date},
        ensure_ascii=False),encoding="utf-8")
    tmp.replace(meta)

def _merge_market_increment(old, fresh, expected, key):
    import math
    from market_sessions import _calendar
    old,new=_date_index(old),_date_index(fresh)
    last=old.index[-1]
    target=pd.Timestamp(expected)
    if new.empty or new.index[-1]!=target or target<=last or new.index[0]>last:
        raise ValueError("시장이력 증분 거래일/중첩 구간 누락")
    previous,overlap=old.loc[new.index[0]:last],new.loc[:last]
    if len(previous)<5 or not previous.index.equals(overlap.index):
        raise ValueError("시장이력 중첩 구간 누락")
    if not all(math.isclose(float(a),float(b),rel_tol=1e-7,abs_tol=1e-5)
               for a,b in zip(previous.Close,overlap.Close)):
        raise ValueError("시장이력 중첩값 변경")
    name="XKRX" if key in ("KOSPI","KOSDAQ") else "XNYS"
    calendar=_calendar(name,target.year)
    sessions=pd.DatetimeIndex([pd.Timestamp(d).date() for d in calendar.sessions_in_range(
        str((last+pd.Timedelta(days=1)).date()),str(target.date()))])
    if not new.loc[new.index>last].index.equals(sessions):
        raise ValueError("신규 마감 거래일 누락")
    return _market_target(pd.concat([old.loc[old.index<new.index[0]],new]),expected)

def _fetch_market_series(key, spec, provider, start_date, end, expected):
    repaired=False
    if provider=="fdr":
        import FinanceDataReader as fdr
        candidate=fdr.DataReader(spec["fdr"],start_date,end)
        source=f"FinanceDataReader {spec['fdr']}"
    else:
        import yfinance as yf
        candidate=yf.download(spec["yahoo"],start=start_date,end=end,interval="1d",
                            auto_adjust=False,progress=False,threads=False,timeout=20)
        if key in ("QQQ","SP500","SOX","VIX") and expected:
            candidate,repaired=_recover_yahoo_close(candidate,spec["yahoo"],expected)
        source=f"Yahoo {spec['yahoo']}" + (" + same-session final regular quote" if repaired else "")
    return _date_index(_market_target(_normalize_market_close(candidate),expected)),source

def get_market_series_bundle(*,start_date="2016-01-01",end_date=None,force_refresh=False,expected_sessions=None):
    """Fetch daily market series with source-identified, exact-session cache.

    Live runs may reuse a checksum-verified close for the *same* settled
    session. A later session requires a validated, same-provider overlap
    append or a full fetch. Never substitute a prior day's index.
    """
    end=(dt.date.today()+dt.timedelta(days=1)).isoformat() if end_date is None else str(pd.Timestamp(end_date).date())
    root=PRICE_CACHE.parent/"indices"
    root.mkdir(parents=True,exist_ok=True)
    frames={};diagnostics={}
    import logging
    logger=logging.getLogger("stock_radar.market_series")
    for key,spec in MARKET_SERIES.items():
        expected=(expected_sessions or {}).get(key)
        # Stable cache for a live index; fixed historical research remains
        # keyed by requested end date.
        path=root/f"{key.lower()}_{start_date}_{'live' if expected else end}.csv"
        attempts=[]
        frame=None;source=None;loaded_cache=False;full_date=None
        cached,meta=_read_market_cache(path,start_date)
        if cached is not None and meta is not None:
            try:
                last=str(cached.index[-1].date())
                if expected and last==expected:
                    frame=_market_target(cached,expected)
                    source=meta["source"];loaded_cache=True
                elif not expected and not force_refresh and cached.index[-1]>=pd.Timestamp(end)-pd.Timedelta(days=12):
                    frame=cached;source=meta["source"];loaded_cache=True
                elif expected and last<expected and (pd.Timestamp(expected)-pd.Timestamp(meta["full_date"])).days<28:
                    # Recheck a 20-day overlap for revisions; never join
                    # different vendors or invent a missing session.
                    provider="fdr" if meta["source"]==f"FinanceDataReader {spec['fdr']}" else (
                         "yahoo" if meta["source"].startswith(f"Yahoo {spec['yahoo']}") else None)
                    if provider:
                        overlap=str((cached.index[-1]-pd.Timedelta(days=20)).date())
                        fresh,source=_fetch_market_series(key,spec,provider,overlap,end,expected)
                        frame=_merge_market_increment(cached,fresh,expected,key)
                        full_date=meta["full_date"]
            except Exception as exc:
                attempts.append(f"index cache/increment: {type(exc).__name__}: {str(exc)[:120]}")
                frame=None;source=None
        if frame is None:
            for provider in ("fdr","yahoo"):
                for attempt in range(1,4):
                    try:
                        frame,source=_fetch_market_series(key,spec,provider,start_date,end,expected)
                        if (frame.index[0]>pd.Timestamp(start_date)+pd.Timedelta(days=10)
                                or ((frame.index[-1]-pd.Timestamp(start_date)).days>400 and len(frame)<200)):
                            raise ValueError("시장지수 장기 이력 누락")
                        full_date=str(frame.index[-1].date())
                        break
                    except Exception as exc:
                        frame=None;source=None
                        attempts.append(f"{provider} try {attempt}: {type(exc).__name__}: {str(exc)[:120]}")
                        if attempt<3:time.sleep(RETRY_DELAYS[min(attempt-1,len(RETRY_DELAYS)-1)])
                if frame is not None:break
        if frame is not None:
            if not loaded_cache:
                _save_market_cache(path,frame,source,full_date or str(frame.index[-1].date()))
            frames[key]=frame
            diagnostics[key]={"status":"cache" if loaded_cache else "ok","source":source,"requested_symbol":spec,
                "first_date":str(frame.index.min().date()),"last_date":str(frame.index.max().date()),
                "observations":len(frame),"failures":attempts}
        else:
            diagnostics[key]={"status":"unavailable","source":None,"requested_symbol":spec,
                "first_date":None,"last_date":None,"observations":0,"failures":attempts}
            logger.error("Market series unavailable %s: %s",key," | ".join(attempts))
    return frames,diagnostics


def get_historical_investor_flows(code,*,start_date="2015-12-01",end_date=None,max_stale_days=7):
    """Fetch/cache dated foreign/institution share flows from Naver's free API.

    The API returns ten trading sessions at a time. ``bizdate`` walks backward
    from the oldest returned session, so this collector can build an auditable
    2015+ history without KRX credentials or a paid feed. Partial histories are
    returned with diagnostics; callers must preserve missing values as NaN.

    ``max_stale_days`` is how old the cached newest session may be before the
    recent edge is refetched. Research passes nothing (7 days); a live screen
    that needs the last published session passes 0. When the cache already
    covers the requested start, paging stops at the cached edge instead of
    re-walking the whole window.
    """
    import logging
    import requests
    code=str(code).strip().zfill(6)
    start=pd.Timestamp(start_date).normalize()
    end=(pd.Timestamp(dt.date.today()) if end_date is None else pd.Timestamp(end_date)).normalize()
    cache_root=PRICE_CACHE.parent/"flows";cache_root.mkdir(parents=True,exist_ok=True)
    path=cache_root/f"naver_{code}.csv";meta_path=path.with_suffix(".json")
    cached=pd.DataFrame(columns=["foreign_net_shares","institution_net_shares"])
    if path.exists():
        try:
            cached=pd.read_csv(path,index_col=0,parse_dates=True)
            cached.index=pd.to_datetime(cached.index).tz_localize(None).normalize()
            cached=cached.apply(pd.to_numeric,errors="coerce").dropna(how="all")
            cached=cached[~cached.index.duplicated(keep="last")].sort_index()
        except Exception:
            cached=pd.DataFrame(columns=["foreign_net_shares","institution_net_shares"])
    rows=cached.to_dict("index") if not cached.empty else {}
    cached_max=cached.index.max().normalize() if not cached.empty else None
    cache_covers_start=bool(not cached.empty and cached.index.min().normalize()<=start)
    requests_n=0;attempts=[];failures=[];pages=0;consecutive_no_progress=0
    session=requests.Session()
    session.headers.update({"User-Agent":"Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131.0 Safari/537.36",
        "Referer":"https://m.stock.naver.com/","Accept":"application/json, text/plain, */*"})

    def parse_count(value):
        if value is None:return float("nan")
        text=str(value).replace(",","").replace("+","").strip()
        return float(text) if text else float("nan")

    # Refresh the recent edge when cache is stale; then page back until the
    # requested historical boundary or a genuinely partial provider response.
    recent_missing=(not rows or max(rows)<end-pd.Timedelta(days=int(max_stale_days)))
    cursors=[None] if recent_missing else []
    oldest=pd.Timestamp(min(rows)) if rows else None
    if oldest is not None and oldest>start and not recent_missing:
        cursors.append(oldest.strftime("%Y%m%d"))
    seen_cursors=set()
    while cursors:
        cursor=cursors.pop(0)
        if cursor in seen_cursors:continue
        seen_cursors.add(cursor)
        params={} if cursor is None else {"bizdate":cursor}
        payload=None
        for attempt in range(1,4):
            requests_n+=1
            try:
                response=session.get(f"https://m.stock.naver.com/api/stock/{code}/trend",params=params,timeout=15)
                if response.status_code in (429,500,502,503,504):
                    raise requests.HTTPError(f"HTTP {response.status_code}",response=response)
                response.raise_for_status();payload=response.json()
                if not isinstance(payload,list):raise ValueError(f"unexpected JSON shape {type(payload).__name__}")
                break
            except Exception as exc:
                message=f"cursor={cursor or 'latest'} try={attempt}: {type(exc).__name__}: {str(exc)[:140]}"
                attempts.append(message)
                if attempt<3:time.sleep(.35*(2**(attempt-1)))
        if payload is None:
            failures.append(attempts[-1] if attempts else "request failed")
            break
        page_rows=[]
        for item in payload:
            try:
                day=pd.to_datetime(str(item["bizdate"]),format="%Y%m%d").normalize()
                foreign=parse_count(item.get("foreignerPureBuyQuant"))
                institution=parse_count(item.get("organPureBuyQuant"))
                if day<=end and (pd.notna(foreign) or pd.notna(institution)):
                    page_rows.append((day,foreign,institution))
            except (KeyError,ValueError,TypeError):continue
        pages+=1
        if not page_rows:
            # An empty response is the normal end of history for a listing
            # whose IPO predates the requested start boundary. A non-empty,
            # unparseable response remains an explicit provider failure.
            if payload:failures.append(f"cursor={cursor or 'latest'}: non-empty page had no usable trend rows")
            break
        before=len(rows)
        for day,foreign,institution in page_rows:
            rows[day]={"foreign_net_shares":foreign,"institution_net_shares":institution}
        page_oldest=min(row[0] for row in page_rows)
        if page_oldest<=start:
            break
        if cache_covers_start and cached_max is not None and page_oldest<=cached_max:
            # The cache already holds everything older than its newest session,
            # so the refreshed page closes the gap: re-walking the window would
            # only repeat rows we already have.
            break
        if len(rows)==before:
            consecutive_no_progress+=1
            if consecutive_no_progress>3:
                failures.append(f"cursor={cursor or 'latest'}: no pagination progress after {consecutive_no_progress} consecutive pages")
                break
            # Naver occasionally repeats the same ten-session page for a
            # cursor on a non-trading day. Step the bizdate back one calendar
            # day and retry; subsequent repeated pages continue stepping back.
            next_cursor=(pd.Timestamp(page_oldest)-pd.Timedelta(days=1)).normalize()
            if cursor is not None:
                next_cursor=min(next_cursor,pd.Timestamp(cursor)-pd.Timedelta(days=1))
            cursors.append(next_cursor.strftime("%Y%m%d"))
            continue
        consecutive_no_progress=0
        next_cursor=page_oldest.strftime("%Y%m%d")
        if next_cursor==cursor:
            failures.append(f"cursor={cursor}: provider cursor did not move")
            break
        cursors.append(next_cursor)
        # Persist every successful page so an interrupted run resumes at the
        # cached oldest date instead of repeating completed requests.
        frame=pd.DataFrame.from_dict(rows,orient="index").sort_index()
        frame.index=pd.to_datetime(frame.index)
        frame.to_csv(path,index_label="Date")

    frame=pd.DataFrame.from_dict(rows,orient="index")
    if not frame.empty:
        frame.index=pd.to_datetime(frame.index).normalize()
        frame=frame.apply(pd.to_numeric,errors="coerce").sort_index()
        frame=frame.loc[(frame.index>=start)&(frame.index<=end)]
        frame=frame[~frame.index.duplicated(keep="last")]
    diagnostics={"ticker":code,"source":"Naver mobile stock trend API","source_url":f"https://m.stock.naver.com/api/stock/{code}/trend",
      "requested_start":str(start.date()),"requested_end":str(end.date()),"first_date":str(frame.index.min().date()) if not frame.empty else None,
      "last_date":str(frame.index.max().date()) if not frame.empty else None,"rows_n":len(frame),"requests_n":requests_n,
      "pages_n":pages,"attempted":requests_n>0 or path.exists(),"available":not frame.empty,"failures":failures,"retry_log":attempts}
    if not frame.empty:
        # Persist every collected row, not just the requested window: a narrow
        # live query (e.g. the last 90 days) must not truncate the auditable
        # history that earlier warmups built up.
        stored=pd.DataFrame.from_dict(rows,orient="index")
        if not stored.empty:
            stored.index=pd.to_datetime(stored.index).normalize()
            stored=stored.apply(pd.to_numeric,errors="coerce")
            stored=stored[~stored.index.duplicated(keep="last")].sort_index()
            stored.to_csv(path,index_label="Date")
        else:
            frame.to_csv(path,index_label="Date")
    meta_path.write_text(json.dumps(diagnostics,ensure_ascii=False,indent=2),encoding="utf-8")
    frame.attrs["collection_diagnostics"]=diagnostics
    if frame.empty:
        logging.getLogger("stock_radar.flows").error("Naver historical investor flow unavailable %s: %s",code,diagnostics)
        raise HistoricalFlowError("Naver mobile API returned no usable investor-flow rows: "+" | ".join(failures or attempts[-3:] or ["empty range/cache"]),diagnostics)
    return frame,"Naver mobile stock trend API (foreign/institution net-buy shares)"


def _yahoo_final_regular_close(ticker, market, expected_day, quote):
    """Use an actual regular-session closing quote, never a pre/post-market print."""
    import math
    from market_sessions import _calendar
    us=market=="US"
    currency="USD" if us else "KRW"
    timezone="America/New_York" if us else "Asia/Seoul"
    if (not isinstance(quote,dict) or quote.get("symbol")!=ticker
            or quote.get("currency")!=currency
            or quote.get("marketState") not in ("PRE","PREPRE","POST","POSTPOST","CLOSED")):
        raise ValueError("확정 정규장 호가 아님")
    stamp=pd.Timestamp(quote["regularMarketTime"],unit="s",tz="UTC")
    expected=pd.Timestamp(expected_day).date()
    if stamp.tz_convert(timezone).date()!=expected:
        raise ValueError("보조 정규장 호가 거래일 불일치")
    close_time=_calendar("XNYS" if us else "XKRX",expected.year).session_close(str(expected))
    if stamp<close_time or stamp>close_time+pd.Timedelta(minutes=20):
        raise ValueError("확정 장마감 호가 시각 불일치")
    price,op,high,low,volume=[float(quote[k]) for k in (
        "regularMarketPrice","regularMarketOpen","regularMarketDayHigh",
        "regularMarketDayLow","regularMarketVolume")]
    if not all(math.isfinite(x) for x in (price,op,high,low,volume)) or min(price,op,high,low)<=0 or volume<=0:
        raise ValueError("보조 정규장 OHLCV 이상")
    if not low<=min(op,price)<=max(op,price)<=high:
        raise ValueError("보조 정규장 OHLC 불일치")
    return price

def verify_recent_close(code, market, primary_date, primary_price, primary_source,
                        tolerance_pct=0.5):
    """Exact-day independent Yahoo close; if daily publication lags, only a
    timestamp-verified final regular-session quote is eligible. No stale or
    same-provider comparison can pass the gate.
    """
    import math
    note={"status":"unverified","secondary_source":"Yahoo Finance",
          "reason":"다른 공급처 확정 종가와 아직 대조되지 않음",
          "tolerance_pct":tolerance_pct,"secondary_close":None,"difference_pct":None}
    source=str(primary_source or "").upper()
    if "YAHOO" in source:
        note["reason"]="주 시세와 보조 시세가 같은 Yahoo 원천"
        return note
    if market=="US":
        independent="STOOQ:" in source
    else:
        # FDR's documented default for a plain domestic stock code is Naver.
        parts=source.split()
        independent="NAVER" in source or (len(parts)>=2 and parts[0] in ("FDR","FINANCEDATAREADER")
                                           and parts[1]==str(code).upper())
    if not independent:
        note["reason"]="주 시세 원천 독립성 미확인"
        return note
    try:
        expected=pd.Timestamp(primary_date).date()
        expected_price=float(primary_price)
        if not math.isfinite(expected_price) or expected_price<=0:
            raise ValueError("주 종가 이상")
        # The exact requested session, not a trailing latest day (which might
        # be earlier due to lag or later due to an unfinished candle).
        ticker=code if market=="US" else code+(".KQ" if market=="KQ" else ".KS")
        import yfinance as yf
        failure=None
        other=None
        try:
            result=yf.download(ticker,start=str(expected-pd.Timedelta(days=7)),
                           end=str(expected+pd.Timedelta(days=1)),interval="1d",
                           auto_adjust=False,progress=False,threads=False,timeout=12)
            if sum(pd.Timestamp(i).date()==expected for i in result.index)!=1:
                raise ValueError("보조 일봉 기준일 누락 또는 중복")
            candles=_normalize_for_session(result,str(expected))
            other=float(candles.Close.iloc[-1])
        except Exception as exc:
            failure=str(exc)[:90]
        if other is None:
            # Daily data can be delayed while a valid final regular close
            # already exists. Check symbol, currency, calendar close time,
            # exact date, market state and OHLCV; never rely on a current quote.
            try:
                quote=yf.Ticker(ticker).get_info()
                other=_yahoo_final_regular_close(ticker,market,expected,quote)
                note["secondary_source"]="Yahoo Finance (same-session final regular quote)"
            except Exception as exc:
                note["reason"]=f"보조 확정 종가 확인 대기: {failure or ''}; {str(exc)[:90]}"
                return note
        if not math.isfinite(other) or other<=0:
            raise ValueError("비정상적 보조 종가")
        diff=100*abs(expected_price/other-1)
        note.update(status=("agree" if diff<=tolerance_pct else "mismatch"),
                    reason=("동일 거래일 보조 종가 일치(거래소 공식 검증 아님)" if diff<=tolerance_pct
                            else "동일 거래일 종가 불일치 — 매매 판단 이용 금지"),
                    secondary_date=str(expected),secondary_close=other,difference_pct=round(diff,4))
    except Exception as exc:
        note["reason"]=f"보조 시세 조회 불가: {str(exc)[:90]}"
    return note


def _summarize_flow(data, ins, foreign, source):
    data=data.sort_index()
    data=data[[ins,foreign]].apply(pd.to_numeric,errors="coerce").dropna()
    if len(data)<20:raise ValueError(f"{source}: 20거래일 중 {len(data)}일만 확인")
    def stat(s):
        streak=0
        for v in s.iloc[::-1]:
            if v>0:streak+=1
            else:break
        return {"1일":int(s.iloc[-1]),"5일":int(s.tail(5).sum()),
                "20일":int(s.tail(20).sum()),"연속 순매수일":streak}
    return {"date":str(pd.Timestamp(data.index[-1]).date()),
            "기관":stat(data[ins]),"외국인":stat(data[foreign]),"source":source}

def _parse_naver_investor_rows(html):
    """Parse the institution/foreign daily net-buy share volume table."""
    import re
    from bs4 import BeautifulSoup
    soup=BeautifulSoup(html,"html.parser")
    candidates=[]
    for table in soup.find_all("table"):
        headers=" ".join(th.get_text(" ",strip=True) for th in table.find_all("th"))
        if not all(v in headers for v in ("기관","외국인","날짜")):
            continue
        rows=[]
        for tr in table.find_all("tr"):
            cells=tr.find_all("td",recursive=False)
            if len(cells)<7:continue
            values=[cell.get_text(" ",strip=True).replace(",","").replace(" ","") for cell in cells]
            if not re.fullmatch(r"20\d{2}\.\d{2}\.\d{2}",values[0]):continue
            try:
                date=pd.to_datetime(values[0],format="%Y.%m.%d")
                # date/close/diff/change/volume/institution net/foreign net/foreign ownership
                rows.append((date,int(values[5]),int(values[6])))
            except (ValueError,TypeError,IndexError):continue
        if rows:candidates.append(rows)
    return max(candidates,key=len) if candidates else []

def _get_naver_flows(code):
    import requests
    session=requests.Session()
    session.headers.update({
        "User-Agent":"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36",
        "Referer":"https://finance.naver.com/",
        "Accept-Language":"ko-KR,ko;q=0.9,en-US;q=0.7"})
    rows=[]
    diagnostics=[]
    for page in range(1,5):
        try:
            response=session.get("https://finance.naver.com/item/frgn.naver",
                                 params={"code":code,"page":page},timeout=10)
            response.raise_for_status()
            response.encoding="euc-kr"
            parsed=_parse_naver_investor_rows(response.text)
            diagnostics.append(f"p{page}:{response.status_code}/{len(parsed)}일/{len(response.content)}B")
            rows.extend(parsed)
            if len({d for d,_,_ in rows})>=20:break
        except requests.RequestException as exc:
            diagnostics.append(f"p{page}:{type(exc).__name__} {str(exc)[:75]}")
            break
    if len({d for d,_,_ in rows})<20:
        raise ValueError("네이버 20거래일 조회 실패 ["+"; ".join(diagnostics)+"]")
    frame=pd.DataFrame(rows,columns=["date","기관","외국인"]).drop_duplicates("date").set_index("date")
    return _summarize_flow(frame,"기관","외국인","네이버 증권 일별 순매매 주수")

def _get_krx_flows(code,end_date):
    from pykrx import stock
    end=pd.Timestamp(end_date).strftime("%Y%m%d")
    start=(pd.Timestamp(end_date)-pd.Timedelta(days=95)).strftime("%Y%m%d")
    data=stock.get_market_trading_volume_by_date(start,end,code,on="순매수")
    if data is None or data.empty:raise ValueError("KRX 수급 데이터 없음")
    ins=next((col for col in data.columns if "기관합계" in str(col)),None)
    foreign=next((col for col in data.columns if "외국인합계" in str(col) or str(col)=="외국인"),None)
    if not ins or not foreign:raise ValueError(f"KRX 투자자별 컬럼 누락: {list(data.columns)}")
    return _summarize_flow(data,ins,foreign,"KRX pykrx 투자자별 순매매")

from functools import lru_cache
import time
from io import StringIO

@lru_cache(maxsize=3)
def _public_flow_snapshot(three_hour_slot):
    """CC BY 4.0 derived settled KRX/KIS share-flow aggregates; one fetch per 3 hours."""
    import requests
    url="https://raw.githubusercontent.com/james-brand/korea-market-data/main/data/foreign-flows-aggregates.csv"
    response=requests.get(url,timeout=12,headers={"User-Agent":"StockRadar200/1.0"})
    response.raise_for_status()
    if len(response.content)<10000:raise ValueError("수급 집계 파일 크기 이상")
    first=response.text.splitlines()[0]
    import re
    date_match=re.search(r"\bas of (\d{4}-\d{2}-\d{2})\b",first,flags=re.I)
    if not date_match:raise ValueError("수급 파일 기준일을 확인할 수 없음")
    as_of=date_match.group(1)
    age=(dt.date.today()-dt.date.fromisoformat(as_of)).days
    if age<0 or age>7:raise ValueError(f"수급 파일 기준일 {as_of} (현재 대비 {age}일) - 오래된 자료")
    df=pd.read_csv(StringIO(response.text),comment="#",dtype={"ticker":str})
    required={"ticker","f_1d_sh","f_5d_sh","f_20d_sh","i_1d_sh","i_5d_sh","i_20d_sh"}
    if not required.issubset(df.columns):raise ValueError(f"수급 컬럼 누락: {sorted(required-set(df.columns))}")
    if len(df)<1000:raise ValueError(f"수급 종목이 비정상적으로 적음: {len(df)}")
    df["ticker"]=df["ticker"].astype(str).str.strip().str.zfill(6)
    for col in required-{"ticker"}:
        df[col]=pd.to_numeric(df[col],errors="coerce")
    frame=df.set_index("ticker")
    return frame,as_of

def _get_public_aggregated_flows(code):
    frame,as_of=_public_flow_snapshot(int(time.time()//10800))
    code=str(code).zfill(6)
    if code not in frame.index:
        raise ValueError(f"종목 {code}은 제3자 수급집계 대상 밖(ETF 등)")
    row=frame.loc[code]
    mapping={"기관":("i_1d_sh","i_5d_sh","i_20d_sh"),
             "외국인":("f_1d_sh","f_5d_sh","f_20d_sh")}
    result={"date":as_of,
            "source":"K-Export Stars/KIS 기반 일별 집계 (CC BY 4.0)",
            "source_url":"https://github.com/james-brand/korea-market-data"}
    for label,cols in mapping.items():
        nums=[row[col] for col in cols]
        if not all(pd.notna(v) for v in nums):raise ValueError(f"{label}: 1·5·20일 수급 누락")
        result[label]={"1일":int(nums[0]),"5일":int(nums[1]),"20일":int(nums[2]),
                       "연속 순매수일":None}
    return result

def get_flows(code,end_date):
    """Use verified settled aggregate first, fall back to KRX when available."""
    if str(code) in ("472150","0262B0"):
        raise ValueError("커버드콜 ETF는 공개 투자자별 수급 집계 대상이 아닙니다. 기술점수만 제공합니다.")
    errors=[]
    # finance.naver.com/item/frgn.naver now redirects to stock.naver.com, so
    # the old HTML table is gone; do not burn ~40 seconds scraping empty pages.
    for provider in (_get_public_aggregated_flows,lambda symbol:_get_krx_flows(symbol,end_date)):
        try:
            result=provider(code)
            gap=(pd.Timestamp(end_date)-pd.Timestamp(result["date"])).days
            if gap<0 or gap>7:
                raise ValueError(f"가격일 {end_date} 대비 수급 기준일 {result['date']} ({gap}일 차이)")
            return result
        except Exception as exc:
            errors.append(f"{'공개 집계' if provider==_get_public_aggregated_flows else 'KRX'}: {str(exc)[:165]}")
    import logging
    logging.getLogger("stock_radar.flows").warning(
        "Investor flow failed %s %s: %s",code,end_date," | ".join(errors))
    raise RuntimeError(" | ".join(errors))
