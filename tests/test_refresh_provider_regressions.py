"""Network-free regressions for exact-date verification and retry eligibility."""
import sys
import types

import pandas as pd
import providers as p
import refresh_health as rh


def frame(dates, closes):
    return pd.DataFrame({"Open":closes,"High":[x+1 for x in closes],
                         "Low":[x-1 for x in closes],"Close":closes,
                         "Volume":1000},index=pd.to_datetime(dates))


def test_yahoo_exact_date_selected_even_if_later_candle_exists(monkeypatch):
    received=[]
    def download(ticker,**kwargs):
        received.append((ticker,kwargs))
        return frame(["2026-12-22","2026-12-23","2026-12-24"],[99,100,102])
    monkeypatch.setitem(sys.modules,"yfinance",types.SimpleNamespace(download=download))
    note=p.verify_recent_close("093320","KQ","2026-12-23",100,"FinanceDataReader NAVER:093320")
    assert note["status"]=="agree" and note["secondary_date"]=="2026-12-23"
    assert received[0][1]["end"]=="2026-12-24"


def test_unverified_source_or_same_yahoo_source_never_pass(monkeypatch):
    def fail(*args,**kwargs):
        raise AssertionError("network should not be consulted")
    monkeypatch.setitem(sys.modules,"yfinance",types.SimpleNamespace(download=fail))
    for source in ["yahoo 093320.KQ incremental","validated local cache","unknown vendor"]:
        assert p.verify_recent_close("093320","KQ","2026-12-23",100,source)["status"]=="unverified"


def test_exact_session_final_quote_only(monkeypatch):
    import market_sessions
    close=pd.Timestamp("2026-12-23T06:30:00Z")
    monkeypatch.setattr(market_sessions,"_calendar",lambda *a:types.SimpleNamespace(session_close=lambda _:close))
    quote={"symbol":"093320.KQ","currency":"KRW","marketState":"POST",
           "regularMarketTime":int(close.timestamp()),"regularMarketPrice":100,
           "regularMarketOpen":99,"regularMarketDayHigh":101,
           "regularMarketDayLow":98,"regularMarketVolume":1000}
    mod=types.SimpleNamespace(download=lambda *a,**kw:frame(["2026-12-22"],[99]),
         Ticker=lambda _:types.SimpleNamespace(get_info=lambda:quote))
    monkeypatch.setitem(sys.modules,"yfinance",mod)
    note=p.verify_recent_close("093320","KQ","2026-12-23",100,"FinanceDataReader NAVER:093320")
    assert note["status"]=="agree" and "final regular" in note["secondary_source"]
    for key,bad in [("marketState","REGULAR"),("currency","USD"),
                    ("regularMarketTime",int((close-pd.Timedelta(days=1)).timestamp())),
                    ("regularMarketTime",int((close-pd.Timedelta(minutes=1)).timestamp())),
                    ("regularMarketDayLow",101),("symbol","OTHER.KQ")]:
        changed=dict(quote,**{key:bad})
        mod.Ticker=lambda _:types.SimpleNamespace(get_info=lambda:changed)
        assert p.verify_recent_close("093320","KQ","2026-12-23",100,"FinanceDataReader NAVER:093320")["status"]=="unverified"


def test_primary_cached_source_provenance(monkeypatch):
    cached=frame(["2026-12-22","2026-12-23"],[99,100])
    monkeypatch.setattr(p,"_verified_price_cache",lambda *a:(cached,{"provider":"yahoo","symbol":"093320.KQ"}))
    fr,source=p._incremental_prices(None,"093320","KQ",1,"2026-12-23")
    assert len(fr)==2 and "yahoo" in source and "093320.KQ" in source
    assert p.verify_recent_close("093320","KQ","2026-12-23",100,source)["status"]=="unverified"


def test_market_cache_is_exact_session_and_checksum_checked(monkeypatch,tmp_path):
    monkeypatch.setattr(p,"PRICE_CACHE",tmp_path/"prices")
    monkeypatch.setattr(p,"MARKET_SERIES",{"QQQ":{"fdr":"QQQ","yahoo":"QQQ"}})
    monkeypatch.setattr(p.time,"sleep",lambda *_:None)
    day="2026-12-23"
    series=pd.DataFrame({"Close":[99,100]},index=pd.to_datetime(["2026-12-22",day]))
    calls=[]
    def fetch(*args):
        calls.append(args)
        return series,"FinanceDataReader QQQ"
    monkeypatch.setattr(p,"_fetch_market_series",fetch)
    kwargs=dict(start_date="2026-12-22",force_refresh=True,expected_sessions={"QQQ":day})
    a,b=p.get_market_series_bundle(**kwargs)
    assert b["QQQ"]["status"]=="ok" and len(calls)==1
    a,b=p.get_market_series_bundle(**kwargs)
    assert b["QQQ"]["status"]=="cache" and len(calls)==1
    def unavailable(*args):
        raise ValueError("market close missing")
    monkeypatch.setattr(p,"_fetch_market_series",unavailable)
    new=dict(kwargs,expected_sessions={"QQQ":"2026-12-24"})
    a,b=p.get_market_series_bundle(**new)
    assert "QQQ" not in a and b["QQQ"]["status"]=="unavailable"
    path=tmp_path/"indices"/"qqq_2026-12-22_live.csv"
    path.write_text(path.read_text()+"\n",encoding="utf-8")
    a,b=p.get_market_series_bundle(**kwargs)
    assert "QQQ" not in a and b["QQQ"]["status"]=="unavailable"


def test_health_retries_quote_pending_but_not_confirmed_short_history(monkeypatch):
    monkeypatch.setattr(rh,"latest_closed_session",lambda c,now:"2026-12-23")
    row={"ticker":"093320","signal_date":"2026-12-23",
         "quote_check":{"status":"unverified"}}
    cohorts={c:{"signal_bar_date":"2026-12-23","today_signals":[]} for c in ("KOSPI","KOSDAQ","TIGER_ETF","SOXL")}
    data={"cohorts":cohorts,"paper_portfolio":{"schema":2,"account":{}},
          "us_research":{"status":"ok","index":{"bar_date":"2026-12-23"},
                         "verdicts":[{}],"missing":[{"ticker":"NEW","category":"insufficient_bars"}],
                         "universe":{"fallback_asof":"2026-12-21","tickers":[f"T{i}" for i in range(100)]}},
          "general_watch":{"groups":{"KOSDAQ":{"rows":[]}}}}
    assert rh.issues(data)==[]
    cohorts["KOSDAQ"]["today_signals"]=[row]
    data["general_watch"]["groups"]["KOSDAQ"]["rows"]=[row]
    assert rh.issues(data)==["quote verification pending: 1"]
    assert rh.issues(data,include_quote_pending=False)==[]
