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
INITIAL = 1_000_000_000
DAILY_BUDGET = 100_000_000
MAX_POSITION_PCT = 0.02
GRADE_WEIGHT = {"매수": 2, "관심": 1}
FEE = 0.00175  # assumed each side; not a broker's actual rate
MAX_OPEN_GAP_PCT = 4.0
HOLD = 10
INTAKE = 30
GRADES = ("매수", "관심")
US = {"SOXL", "US"}
INDEX = {"KOSPI":"KOSPI", "KOSDAQ":"KOSPI", "TIGER_ETF":"KOSPI", "SOXL":"QQQ", "US":"QQQ"}
VERSION = 2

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
    # Independent exchange close + settlement, including shortened sessions.
    # The macro frame must never turn an unfinished candle into a closed session.
    try:
        from market_sessions import latest_closed_session
        cutoff=latest_closed_session(cohort,now)
    except Exception:
        return []
    return [d for d in dates(macro.get(INDEX.get(cohort))) if d <= cutoff]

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

def _next_open(cohort, day):
    """Independent exchange-calendar deadline; holidays/closures are not entry days."""
    try:
        from market_sessions import _calendar
        name = "XNYS" if cohort in US else "XKRX"
        cal = _calendar(name, pd.Timestamp(day).year)
        return pd.Timestamp(cal.session_open(cal.next_session(pd.Timestamp(day)))).tz_convert("UTC")
    except Exception:
        return None

def fresh_cohort(cohort, block, macro, now):
    ds = _market_dates(macro,cohort,now)
    if not ds or str(block.get("signal_bar_date")) != ds[-1]:
        return False
    try:
        from market_sessions import latest_closed_session
        if latest_closed_session(cohort,now)!=ds[-1]:
            return False
    except Exception:
        return False
    deadline = _next_open(cohort, ds[-1])
    # Capture a confirmed closed session any time before the next actual market open.
    # Retries after the opening bell must never manufacture an earlier entry.
    return deadline is not None and now.tz_convert("UTC") < deadline

def initial():
    return {"schema":VERSION,"experiment_start":START,"intake_sessions":INTAKE,
            "hold_sessions":HOLD,"assumed_cost_each_side":FEE,"daily_budget":DAILY_BUDGET,
            "initial_krw":INITIAL,"max_position_pct":MAX_POSITION_PCT,"grade_weights":GRADE_WEIGHT.copy(),
            "account":{"cash":float(INITIAL),"positions":[],"trades":[],"realized":0.0},
            "signals":{},"scans":{},"history":{},"updated_at_kst":None}

def migrate(previous):
    """Merge old sleeves without resetting history or making duplicate historical trades."""
    if not isinstance(previous,dict) or not previous:
        return initial()
    if previous.get("schema")==VERSION:
        return copy.deepcopy(previous)
    if previous.get("schema")!=1 or set(previous.get("accounts", {})) != set(GRADES):
        raise ValueError("지원하지 않는 가상계좌 기록 형식; 기존 상태 보존")
    old=copy.deepcopy(previous)
    sleeves=old.pop("accounts")
    state=initial()
    state.update({k:v for k,v in old.items() if k not in {"schema","daily_budget_each","summary","history"}})
    state["account"]={"cash":sum(float(sleeves[g]["cash"]) for g in GRADES),
                      "positions":[{**r,"grade":g} for g in GRADES for r in sleeves[g]["positions"]],
                      "trades":[{**r,"grade":g} for g in GRADES for r in sleeves[g]["trades"]],
                      "realized":sum(float(sleeves[g]["realized"]) for g in GRADES)}
    state["migration"]={"from_schema":1,"legacy_history":old.get("history",{})}
    # The legacy balances remain available as audit evidence, not as current funded accounts.
    for day,report in old.get("history",{}).items():
        groups={g:{k:v for k,v in report.get(g,{}).items() if k in
                   {"market_value","realized","open_n","closed_n","wins","stale_valuation_n","signals_n","skipped_n"}}
                for g in GRADES}
        total=report.get("total",{}).copy()
        for key in ("cash","market_value","realized","open_n","closed_n","wins","signals_n","skipped_n","stale_valuation_n"):
            total[key]=sum(report.get(g,{}).get(key,0) for g in GRADES)
        state["history"][day]={**groups,"total":total}
    state["summary"]=summary(state)
    return state

def _symbol_key(p):
    # SOXL may also occur in the US universe; identity is country+exchange ticker.
    return ("US" if p["cohort"] in US else "KR",p["ticker"])

def _weighted_allocations(ready, budget, cap):
    """Redistribute residual only among uncapped candidates, preserving 2:1 grade weights."""
    alloc=[0.0]*len(ready)
    pending=list(range(len(ready)))
    left=max(0.0,budget)
    while pending and left>1e-8:
        total_weight=sum(GRADE_WEIGHT[ready[i][0]["grade"]] for i in pending)
        shares={i:left*GRADE_WEIGHT[ready[i][0]["grade"]]/total_weight for i in pending}
        capped=[i for i in pending if shares[i]>=cap-alloc[i]]
        if not capped:
            for i in pending:
                alloc[i]+=shares[i]
            break
        for i in capped:
            amount=max(0.0,cap-alloc[i])
            alloc[i]+=amount
            left=max(0.0,left-amount)
            pending.remove(i)
    return alloc

def _grade(row):
    bde=(row.get("stages") or {}).get("B+D+E") or {}
    return "매수" if bde.get("accepted") is True and (row.get("elite") or {}).get("s_plus") is True else "관심"

def update(previous, snapshot, frames, macro, now=None):
    now=_asof(now)
    state=migrate(previous)
    acc=state["account"]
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
            # A first unverified quote can recover only until the next actual market open.
            if prior and not (prior.get("status")=="PENDING_VERIFY" or
                              (prior.get("status")=="SKIP_DATA" and prior.get("reason")=="시세 교차검증 실패/미확인")):
                continue
            reason=None
            status="PENDING"
            gate=quote_gate.classify(row.get("quote_check"))
            if row.get("market_regime")=="RISK_OFF" or diag.get("market_regime")=="RISK_OFF":
                status,reason="SKIP_DATA","시장 위험국면 차단"
            elif not positive(row.get("close")):
                status,reason="SKIP_DATA","신호 종가 없음"
            elif gate==quote_gate.UNVERIFIED:
                status,reason="PENDING_VERIFY","개장 전 시세 교차검증 대기"
            elif row.get("quote_blocked") or gate not in (quote_gate.PASS,quote_gate.WARN):
                status,reason="SKIP_DATA","시세 교차검증 불일치"
            if prior and state.get("processed_through",{}).get(cohort,"")>day:
                continue
            # Preserve the first captured signal classification, time, and origin.
            state["signals"][sid]={"id":sid,"cohort":cohort,"ticker":ticker,"name":row.get("name") or ticker,
                "grade":(prior or {}).get("grade") or _grade(row),
                "signal_origin":(prior or {}).get("signal_origin") or row.get("signal_origin") or "elite_pattern",
                "signal_date":day,"captured_at":(prior or {}).get("captured_at") or now.isoformat(),
                "verified_at":now.isoformat() if status=="PENDING" else None,
                "first_signal_close":(prior or {}).get("first_signal_close") or (prior or {}).get("signal_close") or positive(row.get("close")),
                "signal_close":positive(row.get("close")),"status":status,"reason":reason,
                "quote_check":row.get("quote_check")}
    for sig in state["signals"].values():
        if sig.get("status")=="PENDING_VERIFY":
            deadline=_next_open(sig["cohort"],sig["signal_date"])
            if deadline is not None and now.tz_convert("UTC")>=deadline:
                sig.update(status="SKIP_DATA",reason="개장 전까지 시세 교차검증 미완료")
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
    for pos in acc["positions"]:
        days.update(d for d in market_dates[pos["cohort"]] if d >= pos["entry_date"])
    # Recompute possible close days of new entries too; same-day entry/exit not allowed.
    for cohort in INDEX:
        days.update(d for d in market_dates[cohort] if d>=START)
    for day in sorted(days):
        # Shared cash and daily budget; later markets/retries cannot spend the cap again.
        pending=sorted([s for s in events.get(day,[]) if s["status"]=="PENDING"],
                       key=lambda s:(-GRADE_WEIGHT[s["grade"]],s["cohort"],s["ticker"]))
        ready=[]; held={_symbol_key(p) for p in acc["positions"]}
        for s in pending:
            s["entry_date"]=day
            key=_symbol_key(s)
            if key in held:
                s.update(status="SKIP_DUPLICATE",reason="통합계좌 동일 종목 보유·신호 중복")
                continue
            # A legacy/corrupt late verification can never generate a retrospective fill.
            deadline=_next_open(s["cohort"],s["signal_date"])
            try:
                verified=pd.Timestamp(s.get("verified_at"))
                verified=verified.tz_localize("Asia/Seoul") if verified.tzinfo is None else verified
                if deadline is None or pd.isna(verified) or verified.tz_convert("UTC")>=deadline:
                    raise ValueError("late verification")
            except Exception:
                s.update(status="SKIP_DATA",reason="개장 전 검증 시각 미확인")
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
            ready.append((s,px,fx));held.add(key)
        used=sum(float(p["cost"]) for p in [*acc["positions"],*acc["trades"]] if p["entry_date"]==day)
        budget=min(max(0,DAILY_BUDGET-used),max(0,acc["cash"]))
        equity=acc["cash"]+sum(p["last_value"] for p in acc["positions"])
        allocations=_weighted_allocations(ready,budget,max(0,equity*MAX_POSITION_PCT))
        for (s,px,fx),alloc in zip(ready,allocations):
            unit=px*fx
            qty=math.floor(min(alloc,acc["cash"])/(unit*(1+FEE)))
            if qty<=0:
                s.update(status="SKIP_CASH",reason="통합예산·종목 상한 내 1주 매수 불가")
                continue
            cost=qty*unit*(1+FEE)
            acc["cash"]-=cost
            pos={**s,"status":"OPEN","entry_price":px,"entry_fx":fx,"shares":qty,"cost":cost,
                 "last_value":qty*unit,"last_mark_date":day}
            s.update(status="OPEN",entry_price=px,entry_fx=fx,shares=qty,cost=cost)
            acc["positions"].append(pos)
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
    peak=float(INITIAL);mdd=0.0
    for _,report in sorted(state["history"].items()):
        value=report.get("total",{}).get("equity")
        if value is None:continue
        peak=max(peak,value)
        mdd=max(mdd,(peak-value)/peak*100)
    state["summary"]["total"]["max_drawdown_pct"]=round(mdd,3)
    state["finished"]=bool(intake_last and len(kr_dates)>INTAKE and market_dates.get("SOXL") and market_dates["SOXL"][-1]>=intake_last and not acc["positions"]
                           and not any(s["status"] in ("PENDING","PENDING_VERIFY") for s in state["signals"].values()))
    return state

def summary(state):
    acc=state["account"]
    result={}
    for grade in GRADES:
        positions=[p for p in acc["positions"] if p["grade"]==grade]
        trades=[p for p in acc["trades"] if p["grade"]==grade]
        value=sum(p["last_value"] for p in positions)
        open_cost=sum(p["cost"] for p in positions)
        realized=sum(p["profit"] for p in trades)
        result[grade]={"market_value":round(value),"open_cost":round(open_cost),
                       "cumulative_entry_cost":round(open_cost+sum(p["cost"] for p in trades)),
                       "realized":round(realized),"unrealized":round(value-open_cost),
                       "profit":round(realized+value-open_cost),
                       "contribution_pct":round((realized+value-open_cost)/INITIAL*100,3),
                       "open_n":len(positions),"closed_n":len(trades),
                       "wins":sum(p["profit"]>0 for p in trades),
                       "stale_valuation_n":sum(bool(p.get("valuation_warning")) for p in positions),
                       "signals_n":sum(s["grade"]==grade for s in state["signals"].values()),
                       "pending_verify_n":sum(s["grade"]==grade and s["status"]=="PENDING_VERIFY" for s in state["signals"].values()),
                       "skipped_n":sum(s["grade"]==grade and s["status"].startswith("SKIP") for s in state["signals"].values())}
    value=sum(p["last_value"] for p in acc["positions"])
    equity=acc["cash"]+value
    result["total"]={"cash":round(acc["cash"]),"market_value":round(value),
                     "equity":round(equity),"profit":round(equity-INITIAL),
                     "return_pct":round((equity/INITIAL-1)*100,3),
                     "realized":round(acc["realized"])}
    for k in ("open_n","closed_n","wins","signals_n","skipped_n","pending_verify_n","stale_valuation_n"):
        result["total"][k]=sum(result[g][k] for g in GRADES)
    return result
