import unittest
from unittest.mock import patch
from pathlib import Path
import pandas as pd
from market_sessions import latest_closed_session
import snapshot_loader as s
from refresh_health import issues

class RefreshTests(unittest.TestCase):
    def test_calendar_holidays_early_close_timezone(self):
        self.assertEqual(latest_closed_session("KOSPI","2026-12-25 20:30"),"2026-12-24")
        self.assertEqual(latest_closed_session("KOSPI","2026-12-23 09:00"),"2026-12-22")
        self.assertEqual(latest_closed_session("KOSPI","2026-12-23 19:30"),"2026-12-23")
        self.assertEqual(latest_closed_session("US","2026-12-25 03:30"),"2026-12-24")
        self.assertEqual(latest_closed_session("US","2026-12-24 19:30"),"2026-12-23")
        self.assertEqual(latest_closed_session("KOSPI","2026-12-31 20:30"),"2026-12-30")

    def test_latest_source_no_redeploy_and_failed_read_retains_last(self):
        def d(day):return {"generated_at_kst":day+"T20:00:00+09:00","cohorts":{"KOSPI":{}},
                            "price_sources":{}}
        name="live-candidates-latest.json"
        path=Path(s.__file__).resolve().parent/"data"/name
        s._MEMORY.clear()
        with patch.object(s,"_local",return_value=d("2026-12-21")):
            new=s.load_latest(path,enabled=True,fetch=lambda _:d("2026-12-23"))
            self.assertEqual(new["_refresh_source"],"최신 원본")
            self.assertTrue(new["generated_at_kst"].startswith("2026-12-23"))
            s._MEMORY[name]=(0,*s._MEMORY[name][1:])
            def fail(_):raise OSError("network unavailable")
            later=s.load_latest(path,enabled=True,fetch=fail)
            self.assertEqual(later["generated_at_kst"],new["generated_at_kst"])
            self.assertTrue(later["_refresh_warning"])
            s._MEMORY[name]=(0,*s._MEMORY[name][1:])
            old=s.load_latest(path,enabled=True,fetch=lambda _:d("2026-12-22"))
            self.assertEqual(old["generated_at_kst"],new["generated_at_kst"])
            self.assertTrue(old["_refresh_warning"])

    def test_invalid_remote_data_not_counted_as_zero(self):
        s._MEMORY.clear()
        path=Path(s.__file__).resolve().parent/"data"/"live-candidates-latest.json"
        with patch.object(s,"_local",return_value=None):
            self.assertIsNone(s.load_latest(path,enabled=True,fetch=lambda _:{"cohorts":{}}))

    def test_missing_market_and_price_trigger_recovery(self):
        now="2026-12-23 20:30"
        block={"cohorts":{c:{"signal_bar_date":latest_closed_session(c,now)}
                          for c in ("KOSPI","KOSDAQ","TIGER_ETF","SOXL")},
               "us_research":{"status":"ok","index":{"bar_date":"2026-12-22"},
                              "verdicts":[{"ticker":"AMD"}],
                              "universe":{"tickers":[f"T{i:03d}" for i in range(100)],
                                          "fallback_asof":"2026-12-21"}},
               "paper_portfolio":{"schema":2,"account":{}}}
        self.assertEqual(issues(block,now),[])
        block["price_errors"]={"AMD":"NaN"}
        self.assertTrue(issues(block,now))
        block["price_errors"]={}
        block["cohorts"]["KOSPI"]["signal_bar_date"]="2026-12-22"
        self.assertTrue(issues(block,now))

class FinalQuoteTests(unittest.TestCase):
    def test_exact_final_quote_recovers_only_missing_close(self):
        from providers import _recover_yahoo_close,_normalize_for_session
        frame=pd.DataFrame({"Open":[100,105],"High":[110,110],"Low":[95,100],
            "Close":[101,float("nan")],"Volume":[200,300]},index=pd.to_datetime(["2026-12-21","2026-12-22"]))
        q={"currency":"USD","marketState":"PRE","regularMarketTime":1797973201,
           "regularMarketPrice":106,"regularMarketOpen":105,"regularMarketDayHigh":110,
           "regularMarketDayLow":100,"regularMarketVolume":300}
        fixed,yes=_recover_yahoo_close(frame,"TEST","2026-12-22",lambda _:q)
        self.assertTrue(yes)
        self.assertEqual(_normalize_for_session(fixed,"2026-12-22").Close.iloc[-1],106)
        for change in ({"regularMarketTime":1797886800},{"regularMarketVolume":301},
                       {"regularMarketDayLow":90},{"marketState":"REGULAR"},
                       {"regularMarketPrice":120},{"currency":"KRW"}):
            unchanged,yes=_recover_yahoo_close(frame,"TEST","2026-12-22",lambda _:{**q,**change})
            self.assertFalse(yes)
            self.assertTrue(pd.isna(unchanged.Close.iloc[-1]))
        self.assertTrue(pd.isna(frame.Close.iloc[-1]))
