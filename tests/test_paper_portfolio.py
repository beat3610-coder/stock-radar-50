import pandas as pd
import pytest
from paper_portfolio import update, INITIAL, DAILY_BUDGET, FEE, START
from providers import _normalize_for_session
import live_signal_ledger as ledger
import live_screen as live


def frame(ds, price=100, close=110):
    return pd.DataFrame({"Open":price, "High":max(price,close)+1,"Low":min(price,close)-1,
                         "Close":close,"Volume":10000},index=pd.to_datetime(ds))

def row(code, day, buy=True, **extra):
    return {"ticker":code,"signal_date":day,"close":100,"quote_check":{"status":"agree"},
            "stages":{"B+D+E":{"accepted":buy}},"elite":{"s_plus":buy}, **extra}

def snap(day, *rows):
    return {"cohorts":{"KOSPI":{"signal_bar_date":day,"today_signals":rows}}}

def test_cash_no_double_entry_and_close():
    from market_sessions import _calendar
    ds=_calendar("XKRX",2026).sessions_in_range(START,"2027-01-20")[:12]
    fmt=lambda i:str(ds[i].date())
    def run(s,i,snapshot):
        f=frame(ds[:i+1])
        return update(s,snapshot,{"A":f,"B":f},{"KOSPI":f},fmt(i)+" 20:30")
    s=run(None,0,snap(fmt(0),row("A",fmt(0)),row("B",fmt(0),False)))
    assert len(s["signals"])==2
    s=run(s,1,snap(fmt(1),row("A",fmt(1))))
    assert s["summary"]["매수"]["open_n"]==1
    assert s["summary"]["관심"]["open_n"]==1
    assert s["accounts"]["매수"]["cash"]>=INITIAL-DAILY_BUDGET
    s=run(s,2,snap(fmt(2)))
    assert s["signals"][f"KOSPI:A:{fmt(1)}"]["status"]=="SKIP_DUPLICATE"
    unchanged=run(s,2,snap(fmt(2)))
    assert unchanged["summary"]==s["summary"]
    s=run(s,10,snap(fmt(10)))
    assert s["summary"]["매수"]["closed_n"]==1
    assert s["summary"]["관심"]["closed_n"]==1
    assert s["summary"]["total"]["profit"]>0
    for account in s["accounts"].values():
        t=account["trades"][0]
        assert t["profit"]==pytest.approx(t["shares"]*(110*(1-FEE)-100*(1+FEE)))
        assert account["cash"]>=0

def test_blocked_and_missing_do_not_trade():
    d=START;nextd="2026-12-28"
    f=frame([d,nextd])
    s=update(None,snap(d,row("A",d,quote_blocked=True),row("B",d,False),row("C",d,False,market_regime="RISK_OFF")),
             {},{"KOSPI":f.iloc[:1]},d+" 20:30")
    assert s["signals"][f"KOSPI:A:{d}"]["status"]=="SKIP_DATA"
    assert s["signals"][f"KOSPI:C:{d}"]["status"]=="SKIP_DATA"
    s=update(s,snap(nextd),{},{"KOSPI":f},nextd+" 20:30")
    assert s["signals"][f"KOSPI:B:{d}"]["status"]=="SKIP_DATA"
    assert s["summary"]["total"]["equity"]==1_000_000_000

def test_stale_and_unfinished_snapshot_never_intake():
    f=frame(["2026-12-23",START])
    s=update(None,snap("2026-12-23",row("A","2026-12-23")),{"A":f},{"KOSPI":f},START+" 20:30")
    assert not s["signals"]
    s=update(None,snap(START,row("A",START)),{"A":f},{"KOSPI":f},START+" 12:00")
    assert not s["signals"]

def test_explicit_market_close_avoids_bad_future_bar_but_never_hides_expected_bad_bar():
    f=frame(["2026-12-22","2026-12-23","2026-12-24"])
    f.loc["2026-12-24","Close"]=float("nan")
    # Two prior completed bars valid; unfinished row is outside explicit expected session.
    assert str(_normalize_for_session(f,"2026-12-23").index[-1].date())=="2026-12-23"
    with pytest.raises(ValueError):
        _normalize_for_session(f,"2026-12-24")
    with pytest.raises(ValueError):
        _normalize_for_session(f.iloc[:2],"2026-12-24")

def test_blocked_signal_not_counted_as_watch(tmp_path):
    r=row("A",START,quote_blocked=True)
    ledger_state=ledger.update_ledger(snap(START,r),ledger_path=tmp_path/"ledger.json",now=START+" 20:30")
    assert not ledger_state["signals"]
    result=live._cohort_breakdown("KOSPI",total_symbols=1,data_issues={},today=[r],bar_date=START,market_regime="NEUTRAL")
    assert result["data_unavailable"]==1 and result["watch_n"]==result["buy_n"]==0

def test_same_close_retry_adds_recovered_symbols_without_rewriting():
    f=frame([START])
    first=update(None,snap(START,row("A",START)),{"A":f},{"KOSPI":f},START+" 19:30")
    prior=dict(first["signals"][f"KOSPI:A:{START}"])
    second=update(first,snap(START,row("A",START,False),row("B",START)),{"A":f,"B":f},{"KOSPI":f},START+" 21:00")
    assert len(second["signals"])==2
    assert second["signals"][f"KOSPI:A:{START}"]==prior
    assert second["signals"][f"KOSPI:B:{START}"]["status"]=="PENDING"


def test_gap_limit_and_same_day_verified_retry(monkeypatch):
    import market_sessions
    monkeypatch.setattr(market_sessions,"latest_closed_session",lambda cohort,now: START)
    d=START; nextd="2026-12-28"
    s=update(None,snap(d,row("A",d,quote_blocked=True)),{},{"KOSPI":frame([d])},d+" 19:30")
    assert s["signals"][f"KOSPI:A:{d}"]["status"]=="SKIP_DATA"
    s=update(s,snap(d,row("A",d)),{},{"KOSPI":frame([d])},d+" 21:00")
    assert s["signals"][f"KOSPI:A:{d}"]["status"]=="PENDING"
    for price,status in [(104,"OPEN"),(105,"SKIP_GAP"),(96,"OPEN"),(95,"SKIP_GAP")]:
        f=frame([d,nextd],price=price,close=price)
        result=update(s,snap(nextd),{"A":f},{"KOSPI":f},nextd+" 20:30")
        assert result["signals"][f"KOSPI:A:{d}"]["status"]==status

def test_latest_exchange_session_must_match_index(monkeypatch):
    import market_sessions
    monkeypatch.setattr(market_sessions,"latest_closed_session",lambda cohort,now: "2026-12-28")
    d=START
    result=update(None,snap(d,row("A",d)),{},{"KOSPI":frame([d])},d+" 20:30")
    assert result["signals"]=={}
