"""Forward-only, cash-limited paper portfolio. No brokerage integration.
Separate from the signal ledger; every raw candidate receives an auditable verdict.
State is embedded in the live candidate snapshot so the ordinary publish step persists it.
"""
from __future__ import annotations
import copy
import math
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo
import pandas as pd
import quote_gate

START = "2026-12-24"
INITIAL = 500_000_000
DAILY_BUDGET = 50_000_000
FEE = 0.00175  # assumed each side; not a broker's actual rate
MAX_OPEN_GAP_PCT = 4.0
HOLD = 10
INTAKE = 30
GRADES = ("매수", "관심")
US = {"SOXL", "US"}
INDEX = {"KOSPI":"KOSPI", "KOSDAQ":"KOSPI", "TIGER_ETF":"KOSPI", "SOXL":"QQQ", "US":"QQQ"}
VERSION = 1

def positive(x):
    try:
        x = float(x)
        return x if math.isfinite(x) and x > 0 else None
    except (TypeError, ValueError):
        return None

def _asof(now=None):
    n = pd.Timestamp.now(tz="Asia/Seoul") if now is None else pd.Timestamp(now)
    return n.tz_localize("Asia/Seoul") if n.tzinfo is None else n.tz_convert("Asia/Seoul")

def dates(frame):
    if frame is None or getattr(frame,"empty",True):
        return []
    return sorted(set(str(pd.Timestamp(i).date()) for i in frame.index))

def _market_dates(macro, cohort, now):
    local = now.tz_convert("America/New_York") if cohort in US else now
    # Allow only actual *closed* sessions, not today's incomplete candle.
    close = time(16, 15) if cohort in US else time(15, 40)
    cutoff = local.date() if local.time() >= close else local.date()-timedelta(days=1)
    return [d for d in dates(macro.get(INDEX.get(cohort))) if d <= str(cutoff)]

def _at(frame, day, field):
    if frame is None or field not in frame:
        return None
    try:
        matching = frame.loc[[str(pd.Timestamp(i).date()) == day for i in frame.index],field]
        return positive(matching.iloc[-1]) if len(matching) else None
    except (ValueError,TypeError,IndexError):
        return None

def _fx(macro, cohort, day):
    if cohort not in US:
        return 1.0
    # Prior confirmed daily FX, not a future same-day closing rate.
    ds = [d for d in dates(macro.get("USDKRW")) if d < day]
    if not ds or (pd.Timestamp(day)-pd.Timestamp(ds[-1])).days > 5:
        return None
    return _at(macro.get("USDKRW"),ds[-1],"Close")

def fresh_cohort(cohort, block, macro, now):
    ds = _market_dates(macro,cohort,now)
    if not ds or str(block.get("signal_bar_date")) != ds[-1]:
        return False
    # A lagging market-index file cannot declare an older session fresh.
    try:
        from market_sessions import latest_closed_session
        if latest_closed_session(cohort,now)!=ds[-1]:
            return False
    except Exception:
        return False
    local = now.tz_convert("America/New_York") if cohort in US else now
    # Domestic end-of-day intake only; US previous completed session can be captured before open.
    if cohort not in US:
        return str(local.date()) == ds[-1] and local.time() >= time(15,40)
    # Prevent retrospectively entering a signal after next session has opened.
    return (local.time() < time(9,30) or local.time() >= time(16,15)) and (local.date()-pd.Timestamp(ds[-1]).date()).days <= 4

def initial():
    return {"schema":VERSION,"experiment_start":START,"intake_sessions":INTAKE,
            "hold_sessions":HOLD,"assumed_cost_each_side":FEE,"daily_budget_each":DAILY_BUDGET,
            "accounts":{g:{"cash":float(INITIAL),"positions":[],"trades":[],"realized":0.0} for g in GRADES},
            "signals":{},"scans":{},"history":{},"updated_at_kst":None}

def _grade(row):
    bde=(row.get("stages") or {}).get("B+D+E") or {}
    return "매수" if bde.get("accepted") is True and (row.get("elite") or {}).get("s_plus") is True else "관심"

def update(previous, snapshot, frames, macro, now=None):
    now=_asof(now)
    state=copy.deepcopy(previous) if isinstance(previous,dict) and previous.get("schema")==VERSION else initial()
    frames=frames or {};macro=macro or {}
    # No retroactive intake. Count market sessions off KR reference even when signals are zero.
    market_dates={c:_market_dates(macro,c,now) for c in INDEX}
    kr_dates=[d for d in market_dates["KOSPI"] if d >= START]
    intake_last=kr_dates[INTAKE-1] if len(kr_dates)>=INTAKE else None
    state["intake_count"]=min(INTAKE,len(kr_dates))
    for cohort,block in (snapshot.get("cohorts") or {}).items():
        if cohort not in INDEX or not isinstance(block,dict):
            continue
        day=str(block.get("signal_bar_date") or "")
        if day<START or (intake_last and day>intake_last) or not fresh_cohort(cohort,block,macro,now):
            continue
        scan_id=f"{cohort}:{day}"
        # A retry may recover missing symbols on the same date before the next open.
        # Preserve first capture and every existing signal; append newly verified signals only.
        previous_scan=state["scans"].get(scan_id) or {}
        diag=block.get("diagnostics") or {}
        state["scans"][scan_id]={"date":day,"cohort":cohort,
            "captured_at":previous_scan.get("captured_at") or now.isoformat(),
            "last_checked_at":now.isoformat(),
            "symbols":max(previous_scan.get("symbols") or 0,block.get("symbols") or 0),
            "raw":max(previous_scan.get("raw") or 0,len(block.get("today_signals") or [])),
            "regime":diag.get("market_regime")}
        for row in block.get("today_signals") or []:
            ticker=str(row.get("ticker") or "")
            if not ticker or str(row.get("signal_date"))!=day:
                continue
            sid=f"{cohort}:{ticker}:{day}"
            prior=state["signals"].get(sid)
            # A first failed quote check can recover only while the signal is still fresh.
            if prior and not (prior.get("status")=="SKIP_DATA" and prior.get("reason")=="시세 교차검증 실패/미확인"):
                continue
            reason=None
            if row.get("market_regime")=="RISK_OFF" or diag.get("market_regime")=="RISK_OFF":
                reason="시장 위험국면 차단"
            elif row.get("quote_blocked") or quote_gate.classify(row.get("quote_check")) not in (quote_gate.PASS,quote_gate.WARN):
                reason="시세 교차검증 실패/미확인"
            elif not positive(row.get("close")):
                reason="신호 종가 없음"
            if prior and (reason or state.get("processed_through",{}).get(cohort,"")>day):
                continue
            state["signals"][sid]={"id":sid,"cohort":cohort,"ticker":ticker,"name":row.get("name") or ticker,
                "grade":_grade(row),"signal_origin":row.get("signal_origin") or "elite_pattern","signal_date":day,"captured_at":(prior or {}).get("captured_at") or now.isoformat(),
                "verified_at":now.isoformat() if reason is None else None,
                "signal_close":positive(row.get("close")),"status":"SKIP_DATA" if reason else "PENDING",
                "reason":reason}
    # Process each next session by chronological day, buying before closing (no reuse of future cash).
    events={}
    previous_through=state.get("processed_through",{})
    for sig in state["signals"].values():
        if sig["status"]!="PENDING":
            continue
        ds=market_dates[sig["cohort"]]
        nxt=[d for d in ds if d>sig["signal_date"]]
        if nxt:
            if nxt[0] <= previous_through.get(sig["cohort"],""):
                sig.update(status="SKIP_DATA",reason="예정 시초가의 처리 기한 경과")
            else:
                events.setdefault(nxt[0],[]).append(sig)
    days=set(events)
    for acc in state["accounts"].values():
        for p in acc["positions"]:
            days.update(d for d in market_dates[p["cohort"]] if d >= p["entry_date"])
    # Recompute possible close days of new entries too; same-day entry/exit not allowed.
    for cohort in INDEX:
        days.update(d for d in market_dates[cohort] if d>=START)
    for day in sorted(days):
        for grade,acc in state["accounts"].items():
            pending=sorted([s for s in events.get(day,[]) if s["grade"]==grade and s["status"]=="PENDING"],
                           key=lambda s:(s["cohort"],s["ticker"]))
            ready=[]; held={p["ticker"] for p in acc["positions"]}
            for s in pending:
                s["entry_date"]=day
                if s["ticker"] in held:
                    s.update(status="SKIP_DUPLICATE",reason="동일 등급 보유 중")
                    continue
                px=_at(frames.get(s["ticker"]),day,"Open");fx=_fx(macro,s["cohort"],day)
                if px is None or fx is None:
                    s.update(status="SKIP_DATA",reason="예정 시초가/환율 결측")
                    continue
                previous_close=positive(s.get("signal_close"))
                if previous_close is None:
                    s.update(status="SKIP_DATA",reason="신호 종가 없음")
                    continue
                gap_pct=100*(px/previous_close-1)
                s["entry_gap_pct"]=round(gap_pct,4)
                if abs(gap_pct)>MAX_OPEN_GAP_PCT+1e-9:
                    s.update(status="SKIP_GAP",reason="예정 시초가가 신호 종가 대비 ±4% 초과")
                    continue
                ready.append((s,px,fx));held.add(s["ticker"])
            # At most one-tenth of each initial sleeve on a day, split every executable signal equally.
            alloc=min(DAILY_BUDGET,max(0,acc["cash"]))/len(ready) if ready else 0
            for s,px,fx in ready:
                unit=px*fx
                qty=math.floor(alloc/(unit*(1+FEE)))
                if qty<=0:
                    s.update(status="SKIP_CASH",reason="동일 배분 예산으로 1주 매수 불가")
                    continue
                cost=qty*unit*(1+FEE)
                acc["cash"]-=cost
                p={**s,"status":"OPEN","entry_price":px,"entry_fx":fx,"shares":qty,"cost":cost,
                   "last_value":qty*unit,"last_mark_date":day}
                s.update(status="OPEN",entry_price=px,entry_fx=fx,shares=qty,cost=cost)
                acc["positions"].append(p)
            surviving=[]
            for p in acc["positions"]:
                if day<p["entry_date"] or day not in market_dates[p["cohort"]] or day<=previous_through.get(p["cohort"],""):
                    surviving.append(p);continue
                sess=[d for d in market_dates[p["cohort"]] if p["entry_date"]<=d<=day]
                px=_at(frames.get(p["ticker"]),day,"Close");fx=_fx(macro,p["cohort"],day)
                if px is None or fx is None:
                    p["valuation_warning"]="종가/환율 결측; 마지막 정상 평가 유지"
                    surviving.append(p);continue
                # Never roll backward on reruns of historical days.
                if day>=p.get("last_mark_date",""):
                    p.update(last_value=p["shares"]*px*fx,last_mark_date=day,valuation_warning=None)
                if len(sess)>=HOLD:
                    proceeds=p["shares"]*px*fx*(1-FEE)
                    profit=proceeds-p["cost"]
                    acc["cash"]+=proceeds;acc["realized"]+=profit
                    trade={**p,"status":"CLOSED","exit_date":day,"exit_price":px,"exit_fx":fx,
                           "proceeds":proceeds,"profit":profit}
                    acc["trades"].append(trade)
                    state["signals"][p["id"]].update(status="CLOSED",exit_date=day,profit=profit)
                else:
                    surviving.append(p)
            acc["positions"]=surviving
    state["processed_through"]={c:max(ds[-1] if ds else "",previous_through.get(c,"")) for c,ds in market_dates.items()}
    state["updated_at_kst"]=now.isoformat()
    state["summary"]=summary(state)
    # Store only the current day's snapshot; repeat run replaces this date's report.
    state["history"][str(now.date())]=state["summary"]
    for group,start in (("매수",INITIAL),("관심",INITIAL),("total",INITIAL*2)):
        peak=float(start);mdd=0.0
        for _,report in sorted(state["history"].items()):
            value=report.get(group,{}).get("equity")
            if value is None:continue
            peak=max(peak,value)
            mdd=max(mdd,(peak-value)/peak*100)
        state["summary"][group]["max_drawdown_pct"]=round(mdd,3)
    state["finished"]=bool(intake_last and len(kr_dates)>INTAKE and market_dates.get("SOXL") and market_dates["SOXL"][-1]>=intake_last and not any(a["positions"] for a in state["accounts"].values())
                           and not any(s["status"]=="PENDING" for s in state["signals"].values()))
    return state

def summary(state):
    result={}
    for grade,acc in state["accounts"].items():
        value=sum(p["last_value"] for p in acc["positions"])
        equity=acc["cash"]+value
        trades=acc["trades"]
        result[grade]={"cash":round(acc["cash"]),"market_value":round(value),"equity":round(equity),
                       "total_return_pct":round((equity/INITIAL-1)*100,3),
                       "realized":round(acc["realized"]),"open_n":len(acc["positions"]),"closed_n":len(trades),
                       "wins":sum(p["profit"]>0 for p in trades),
                       "stale_valuation_n":sum(bool(p.get("valuation_warning")) for p in acc["positions"]),
                       "signals_n":sum(s["grade"]==grade for s in state["signals"].values()),
                       "skipped_n":sum(s["grade"]==grade and s["status"].startswith("SKIP") for s in state["signals"].values())}
    eq=sum(a["equity"] for a in result.values())
    result["total"]={"equity":eq,"profit":eq-2*INITIAL,"return_pct":round((eq/(2*INITIAL)-1)*100,3)}
    return result
