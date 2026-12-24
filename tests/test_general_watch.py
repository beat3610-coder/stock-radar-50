"""Regression tests for automatic general-interest coverage.

Only local synthetic frames are used; verifiers are injected and no network
request or module-wide monkeypatch is required.
"""
import ast
import copy
from pathlib import Path
import numpy as np
import pandas as pd

from live_screen import _general_flow_at, _general_watch_and_paper
from paper_portfolio import update


def _frame(day, tag=0, n=300):
    dates = pd.bdate_range(end=day, periods=n)
    close = 100 + np.arange(n) * .02 + tag + np.sin(np.arange(n)/20)
    return pd.DataFrame({"Open": close-.1, "High": close+1, "Low": close-1,
                         "Close": close, "Volume": 10000}, index=dates)


def _fixture():
    day, usday = "2026-12-23", "2026-12-22"
    now = pd.Timestamp(day+" 21:00", tz="Asia/Seoul")
    kr = [str(i).zfill(6) for i in range(1,8)]
    us = ["U1","U2","U3","U4"]
    names = {t:t for t in kr+us}
    frames = {t:_frame(day, j*10) for j,t in enumerate(kr)}
    frames.update({t:_frame(usday,j*10+100) for j,t in enumerate(us)})
    frames[kr[5]] = _frame(usday,50)  # stale domestic price
    sources = {t:{"source":"NAVER","last":str(f.index[-1].date())} for t,f in frames.items()}
    flows = {t:pd.DataFrame({"foreign_net_shares":3,"institution_net_shares":5},index=frames[t].index) for t in kr}

    def original(t,buy):
        return {"ticker":t,"name":t,"signal_date":day,"close":float(frames[t].Close.iloc[-1]),
                "stages":{"B+D+E":{"accepted":True}},"elite":{"s_plus":buy},
                "quote_check":{"status":"agree","difference_pct":.1},"quote_blocked":False}
    base={"signal_bar_date":day,"cohorts":{
        "KOSPI":{"today_signals":[original(kr[0],False),original(kr[1],True)],
                 "signal_bar_date":day,"diagnostics":{"market_regime":"NEUTRAL"},"symbols":6},
        "KOSDAQ":{"today_signals":[],"signal_bar_date":day,
                  "diagnostics":{"market_regime":"RISK_OFF"},"symbols":1}},
        "us_research":{"status":"ok","index":{"bar_date":usday},
                       "verdicts":[{"ticker":t,"signal_date":usday,
                                    "state":"통과" if t=="U3" else "미통과"} for t in us]}}
    stages={kr[0]:"상승 신호·매수 유보",kr[1]:"상승 신호·매수 유보",
            kr[2]:"매수 검토",kr[3]:"과열·추격 주의",kr[4]:"축소·매도 검토",
            kr[5]:"상승 신호·매수 유보",kr[6]:"상승 신호·매수 유보",
            "U1":"매수 검토","U2":"과열·추격 주의","U3":"매수 검토","U4":"축소·매도 검토"}
    calls=[]
    def evaluator(x,market,flow):
        t=next(t for t,f in frames.items() if abs(f.Close.iloc[-1]-x.Close.iloc[-1])<1e-6)
        return {"date":str(x.index[-1].date()),"price":float(x.Close.iloc[-1]),
                "signal":stages[t],"entry_reason":"fixture input"}
    def verifier(t,*_):
        calls.append(t)
        return {"status":"unverified"} if t in (kr[3],"U2") else {"status":"agree","difference_pct":.4}
    def run(payload=base, dates=None, tickers=None, **overrides):
        kwargs={"verifier":verifier,"eval_fn":evaluator,
                "regime_fn":lambda *_:{"market_regime":"NEUTRAL"},"nasdaq_tickers":us}
        kwargs.update(overrides)
        dates={"KOSPI":day,"KOSDAQ":day,"NASDAQ100":usday} if dates is None else dates
        tickers={"KOSPI":kr[:6],"KOSDAQ":[kr[6]]} if tickers is None else tickers
        return _general_watch_and_paper(payload,frames,flows,sources,dates,tickers,names,{},now,**kwargs)
    return day,usday,kr,us,base,frames,flows,calls,run


def test_general_watch_union_preserves_research_and_excludes_unverified():
    day,usday,kr,us,base,frames,flows,calls,run=_fixture()
    original=copy.deepcopy(base)
    data,paper=run()
    assert base==original
    assert data["status"]=="partial" and (data["checked"],data["total"])==(10,11)
    assert (data["count"],data["combined_watch_count"],data["general_only_count"],data["paper_added_count"])==(7,6,5,2)
    assert [r["ticker"] for r in paper["cohorts"]["KOSPI"]["today_signals"]]==kr[:4]
    assert not paper["cohorts"]["KOSDAQ"]["today_signals"]
    assert [r["ticker"] for r in paper["cohorts"]["US"]["today_signals"]]==["U1","U2"]
    rows={r["ticker"]:r for g in data["groups"].values() for r in g["rows"]}
    assert rows[kr[2]]["general_kind"]=="demoted_buy" and rows[kr[3]]["general_kind"]=="raw_watch"
    assert not rows[kr[3]]["paper_eligible"] and not rows[kr[6]]["paper_eligible"]
    assert rows[kr[3]]["paper_pending_verify"] and rows["U2"]["paper_pending_verify"]
    assert not rows[kr[6]]["paper_pending_verify"] and data["paper_pending_count"]==2
    assert rows["U1"]["paper_eligible"] and not rows["U2"]["paper_eligible"]
    assert "U3" not in rows and "U4" not in rows and kr[4] not in rows
    assert kr[0] not in calls and kr[1] not in calls and kr[4] not in calls and kr[5] not in calls
    assert _general_flow_at(frames[kr[0]],flows[kr[0]])["외국인"]["20일"]==60
    assert _general_flow_at(frames[kr[0]],flows[kr[0]].iloc[:-1]) is None
    assert _general_flow_at(frames[kr[0]],None) is None
    assert _general_flow_at(frames[kr[0]],flows[kr[0]].assign(foreign_net_shares=np.nan)) is None


def test_general_watch_prior_block_and_time_budget_cannot_promote():
    day,usday,kr,us,base,frames,flows,calls,run=_fixture()
    payload=copy.deepcopy(base)
    row=payload["cohorts"]["KOSPI"]["today_signals"][0]
    row["close"]-=.1
    row["quote_blocked"]=True
    row["quote_check"]={"status":"unverified"}
    conflict,paper=run(payload,tickers={"KOSPI":[kr[0]]},nasdaq_tickers=[])
    assert not conflict["groups"]["KOSPI"]["rows"][0]["paper_eligible"]
    assert paper["cohorts"]["KOSPI"]["today_signals"]==payload["cohorts"]["KOSPI"]["today_signals"]
    budget,paper=run(tickers={"KOSPI":[kr[3]]},nasdaq_tickers=[],verification_budget_sec=0)
    assert budget["status"]=="partial" and budget["quote_budget_excluded"]==1
    assert not budget["groups"]["KOSPI"]["rows"][0]["paper_eligible"]
    unavail,_=run(dates={})
    assert unavail["count"] is None and unavail["combined_watch_count"] is None


def test_general_origin_in_paper_and_us_calendar(monkeypatch):
    import market_sessions
    day,usday,kr,us,base,frames,flows,calls,run=_fixture()
    data,_=run()
    rows={r["ticker"]:r for g in data["groups"].values() for r in g["rows"]}
    trade_day="2026-12-24"
    seen=[]
    def calendar(c,now=None):
        seen.append(c)
        return trade_day
    monkeypatch.setattr(market_sessions,"latest_closed_session",calendar)
    f=_frame(trade_day)
    for c,t,macro,now in [
        ("KOSPI",kr[2],{"KOSPI":f},"2026-12-24 20:30"),
        ("US","U1",{"QQQ":f},"2026-12-25 06:30")]:
        r=dict(rows[t],signal_date=trade_day)
        fixture={"cohorts":{c:{"signal_bar_date":trade_day,"today_signals":[r],
                              "symbols":1,"diagnostics":{"market_regime":"NEUTRAL"}}}}
        state=update(None,fixture,{t:f},macro,now)
        sig=state["signals"][f"{c}:{t}:{trade_day}"]
        assert sig["grade"]=="관심" and sig["signal_origin"]=="general_watch" and sig["status"]=="PENDING"
    assert "US" in seen


def test_general_ui_combined_interest_and_missing(monkeypatch):
    """Load only the actual hero function to avoid starting Streamlit."""
    import bde_dashboard
    import market_sessions
    day,usday,kr,us,base,frames,flows,calls,run=_fixture()
    data,_=run()
    monkeypatch.setattr(bde_dashboard,"market_regimes",lambda d:("",{"KOSPI":"NEUTRAL"}))
    monkeypatch.setattr(market_sessions,"latest_closed_session",lambda c:usday if c in ("US","SOXL","NASDAQ100") else day)
    class UI:
        def markdown(self,html,**kw):self.html=html
        def expander(self,*a,**kw):return self
        def __enter__(self):return self
        def __exit__(self,*a):pass
        def caption(self,*a):pass
        def warning(self,*a):pass
        def dataframe(self,*a,**kw):self.rows=a[0]
    st=UI()
    app=Path(__file__).resolve().parents[1]/"app.py"
    tree=ast.parse(app.read_text(encoding="utf-8"))
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="render_dashboard_hero")
    env={"st":st}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),"app.py","exec"),env)
    render=env["render_dashboard_hero"]
    ui=copy.deepcopy(base)
    ui.update({"general_watch":data,"screening_breakdown":{"buy_n":1,"watch_n":1,
                "total_symbols":7,"valid_symbols":6,"data_unavailable":1}})
    render(ui)
    assert "6건" in st.html and "정예 1 · 일반 추가 5" in st.html and "확인된 관심 종목" in st.html
    assert len(st.rows)==7
    ui["general_watch"]={"status":"unavailable","count":None}
    render(ui)
    assert "정예 관심 종목" in st.html and "일반 관심 미확인" in st.html
