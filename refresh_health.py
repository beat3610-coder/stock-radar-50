"""Detect incomplete/stale close snapshots independently of the data provider."""
from market_sessions import latest_closed_session

def issues(data, now=None, *, include_quote_pending=True):
    issues=[]
    if not isinstance(data,dict):return ["snapshot missing"]
    cohorts=data.get("cohorts") or {}
    for c in ("KOSPI","KOSDAQ","TIGER_ETF","SOXL"):
        target=latest_closed_session(c,now)
        if (cohorts.get(c) or {}).get("signal_bar_date") != target:
            issues.append(f"{c}: need {target}")
    us=data.get("us_research") or {}
    expected=latest_closed_session("NASDAQ100",now)
    if us.get("status")!="ok" or (us.get("index") or {}).get("bar_date")!=expected:
        issues.append("NASDAQ100: latest index/research missing")
    # Young listings with a confirmed current close but too few historical
    # candles are excluded from the research rule, not a fetch failure.
    transient=[row for row in (us.get("missing") or [])
               if row.get("category")!="insufficient_bars"]
    if transient:issues.append(f"NASDAQ100: price/data failures {len(transient)}")
    if not us.get("verdicts"):issues.append("NASDAQ100: no evaluated tickers")
    universe=us.get("universe") or {}
    tickers=universe.get("tickers") or []
    if len(tickers)!=100 or len(set(tickers))!=100 or universe.get("fallback_asof")!="2026-12-21":
        issues.append("NASDAQ100: current 100-company universe unconfirmed")
    if data.get("price_errors"):issues.append(f"price failures: {len(data['price_errors'])}")
    pending=set()
    for c,b in cohorts.items():
        for r in b.get("today_signals") or []:
            if (r.get("quote_check") or {}).get("status")=="unverified":
                pending.add((c,r.get("ticker"),r.get("signal_date")))
    general=data.get("general_watch") or {}
    for c,g in (general.get("groups") or {}).items():
        for r in g.get("rows") or []:
            if (r.get("quote_check") or {}).get("status")=="unverified":
                pending.add((c,r.get("ticker"),r.get("signal_date")))
    # A later run must retry verification even when the primary close dates
    # are already complete. Keep unverified results visible, never call clean.
    if include_quote_pending:
        if pending:issues.append(f"quote verification pending: {len(pending)}")
        if general.get("quote_budget_excluded"):issues.append("quote verification time budget exhausted")
    if data.get("paper_portfolio_error") or (data.get("live_signal_ledger") or {}).get("error"):
        issues.append("ledger update failure")
    paper=data.get("paper_portfolio") or {}
    if paper.get("schema")!=2 or not isinstance(paper.get("account"),dict):
        issues.append("unified paper state missing")
    return issues
