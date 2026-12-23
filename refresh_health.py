"""Detect incomplete/stale close snapshots independently of the data provider."""
from market_sessions import latest_closed_session

def issues(data, now=None):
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
    if us.get("missing"):issues.append("NASDAQ100: missing tickers")
    if not us.get("verdicts"):issues.append("NASDAQ100: no evaluated tickers")
    if data.get("price_errors"):issues.append(f"price failures: {len(data['price_errors'])}")
    if data.get("paper_portfolio_error") or (data.get("live_signal_ledger") or {}).get("error"):
        issues.append("ledger update failure")
    if (data.get("paper_portfolio") or {}).get("schema")!=1:issues.append("paper state missing")
    return issues
