"""Independent closed-session reference for KRX/NYSE (including holidays and early closes)."""
from functools import lru_cache
import pandas as pd
import exchange_calendars as xc

US = {"US", "SOXL", "NASDAQ100"}
@lru_cache(maxsize=8)
def _calendar(name, year):
    return xc.get_calendar(name, start=f"{year-1}-12-01", end=f"{year+1}-02-01")

def latest_closed_session(cohort, now=None, settle_minutes=10):
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    now = now.tz_localize("Asia/Seoul") if now.tzinfo is None else now
    name = "XNYS" if cohort in US else "XKRX"
    local = now.tz_convert("America/New_York" if name=="XNYS" else "Asia/Seoul")
    cal = _calendar(name, local.year)
    for session in reversed(cal.sessions_in_range(str(local.date()-pd.Timedelta(days=14)),str(local.date()))):
        if cal.session_close(session)+pd.Timedelta(minutes=settle_minutes) <= now.tz_convert("UTC"):
            return str(session.date())
    raise ValueError("거래소 일정 확인 실패")
