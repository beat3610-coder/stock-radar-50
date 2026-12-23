"""미국장 실시간 시세(프리·정규·애프터·야간) · 나스닥100 연구 실시간 재계산 · 야간 급락 경고등.

왜 필요한가
- 2026-12-07(월) 11:00 KST부터 미국 나스닥/NYSE Arca의 23시간 거래가 시작된다. 국내 장이
  열려 있는 낮 시간에도 미국장이 함께 움직이므로 화면에서 (1) 나스닥100(QQQ)·QLD·SOXL의
  최신 시세를 직전 정규장 종가와 비교해 보여 주고, (2) 그 가격으로 나스닥100 '연구 매수'
  조건을 다시 계산해 보여 주고, (3) 미국장이 크게 급락 중이면 국내 매수 진입 주의 경고를
  띄운다.

지키는 선
- 시세는 Yahoo(yfinance)의 일봉과 1분봉(프리·애프터 포함)만 쓴다. 값이 비었거나 휴장이면
  직전 정규장 종가로 폴백하고 그 사실을 문구에 적는다. 없는 값을 추정해 채우지 않는다.
- 네트워크 실패가 화면을 멈추게 하지 않는다. 모든 조회는 제한 시간 안에서만 기다리고,
  실패하면 조용히 '판정 불가'로 돌아간다(경고를 지어내지 않는다).
- 경고는 '지금 진행 중인 세션'의 값으로만 켠다. 마지막 체결이 오래된 값(기본 45분 초과)이면
  경고 대신 '마지막 세션 기준' 참고 문구만 남긴다.
- 연구 판정 재계산은 표시용이다. 장중·장외 임시 봉이므로 매매 신호로 올리지 않고, 확정
  일봉으로 계산한 기존 배지(`🟢 매수(연구)`)는 그대로 둔다. 두 값이 다르면 다른 값이라고 적는다.

기준(명시)
- 등락률 = (마지막 체결가 ÷ 직전 정규장 종가 - 1) × 100. 직전 정규장 종가 = 마지막으로
  16:00 ET에 끝난 정규장 종가(오늘 정규장이 아직 안 끝났으면 그 전날 종가).
- 급락 경고: QQQ(나스닥100) ≤ -3.0%일 때 켠다. QQQ 시세를 못 받았거나 레버리지 상품만
  움직인 경우를 위해 QLD(2배) ≤ -6.0%, SOXL(반도체 3배) ≤ -9.0%도 같은 -3% 상당 기준으로
  함께 본다(어느 지표 때문에 켰는지 문구에 적는다).
"""
from __future__ import annotations

import datetime as dt
from concurrent.futures import ThreadPoolExecutor
from zoneinfo import ZoneInfo

import pandas as pd

import us_etf_elite_audit as research
import us_research_badge

ET = ZoneInfo("America/New_York")
KST = ZoneInfo("Asia/Seoul")

WATCH_TICKERS = (
    ("QQQ", "나스닥100 (QQQ)"),
    ("QLD", "QLD · 나스닥100 2배"),
    ("SOXL", "SOXL · 반도체 3배"),
)
TICKER_NAMES = dict(WATCH_TICKERS)
TICKER_NAMES.update({"SPY": "S&P500 (SPY)", "SOXX": "반도체 (SOXX)"})

CRASH_PCT = -3.0
LEVERAGED_CRASH_PCT = {"QLD": -6.0, "SOXL": -9.0}
LEVERAGED_NOTE = {
    "QLD": "QLD 2배 상품 기준(-6.0% = 나스닥100 -3.0% 상당)",
    "SOXL": "SOXL 반도체 3배 상품 기준(-9.0% = 반도체지수 -3.0% 상당)",
}
FRESH_MINUTES = 45          # 이보다 오래된 체결은 '진행 중'이 아니라 '마지막 세션'으로 본다
SESSION_GAP_MINUTES = 30    # 세션이 끊긴 것으로 보는 봉 간격
MAX_RESEARCH_CODES = 12     # 실시간 재계산에 쓸 종목 상한(가벼운 조회 유지)
DOWNLOAD_TIMEOUT_SECONDS = 12
TOTAL_TIMEOUT_SECONDS = 20

QUOTE_SOURCE = "Yahoo Finance (yfinance 1분봉 · 프리/애프터 포함)"


# --------------------------------------------------------------------------- #
# 시간 · 숫자 도우미
# --------------------------------------------------------------------------- #
def _now_et(now=None) -> pd.Timestamp:
    ts = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    ts = pd.Timestamp(ts)
    if ts.tzinfo is None:
        return ts.tz_localize(ET)
    return ts.tz_convert(ET)


def _finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or abs(number) == float("inf"):
        return None
    return number


def session_label(ts) -> str:
    """ET 시각 → 세션 이름. 23시간 거래의 20:00~04:00 구간은 '야간(장외)'로 부른다."""
    t = pd.Timestamp(ts)
    t = t.tz_localize(ET) if t.tzinfo is None else t.tz_convert(ET)
    minutes = t.hour * 60 + t.minute
    if minutes < 4 * 60:
        return "야간(장외)"
    if minutes < 9 * 60 + 30:
        return "프리마켓"
    if minutes < 16 * 60:
        return "정규장"
    if minutes < 20 * 60:
        return "애프터아워"
    return "야간(장외)"


def _kst_text(ts) -> str:
    t = pd.Timestamp(ts)
    t = t.tz_localize(ET) if t.tzinfo is None else t
    return t.tz_convert(KST).strftime("%m-%d %H:%M")


# --------------------------------------------------------------------------- #
# 시세 프레임 정리
# --------------------------------------------------------------------------- #
def _clean(frame):
    """OHLCV 프레임을 정리한다. 비었으면 None(추정 금지)."""
    if frame is None:
        return None
    try:
        if frame.empty:
            return None
    except Exception:
        return None
    f = frame.copy()
    if isinstance(f.columns, pd.MultiIndex):
        f.columns = f.columns.get_level_values(0)
    f.columns = [str(c).strip().title() for c in f.columns]
    if "Close" not in f.columns:
        return None
    for col in ("Open", "High", "Low", "Close", "Volume"):
        if col in f.columns:
            f[col] = pd.to_numeric(f[col], errors="coerce")
    f = f[f["Close"].notna() & (f["Close"] > 0)]
    if f.empty:
        return None
    return f[~f.index.duplicated(keep="last")].sort_index()


def _ticker_frame(data, ticker):
    """yfinance 다종목 응답(MultiIndex)에서 한 종목 프레임을 꺼낸다."""
    if data is None:
        return None
    try:
        if data.empty:
            return None
    except Exception:
        return None
    if not isinstance(data.columns, pd.MultiIndex):
        return data
    for level in (1, 0):
        try:
            names = list(data.columns.get_level_values(level).unique())
        except Exception:
            continue
        if ticker in names:
            return data.xs(ticker, axis=1, level=level)
    return None


def _current_session_frame(intraday, gap_minutes: int = SESSION_GAP_MINUTES):
    """마지막 체결과 이어진 봉만 '지금 세션'으로 본다(30분 이상 끊기면 새 세션)."""
    if intraday is None or len(intraday) == 0:
        return intraday
    gaps = intraday.index.to_series().diff().dt.total_seconds()
    start = len(intraday) - 1
    while start > 0:
        gap = gaps.iloc[start]
        if pd.isna(gap) or gap > gap_minutes * 60:
            break
        start -= 1
    return intraday.iloc[start:]


def _baseline_from_intraday(intraday, now_et: pd.Timestamp):
    """일봉이 없을 때 1분봉의 정규장 종가로 기준선을 만든다(마지막으로 끝난 16:00 ET)."""
    if intraday is None or len(intraday) == 0:
        return None, None, None
    closes = {}
    for ts, value in intraday["Close"].items():
        t = pd.Timestamp(ts)
        t = t.tz_localize(ET) if t.tzinfo is None else t.tz_convert(ET)
        # A last premarket trade or a 14:00 observation is not the regular close.
        # Only the final minute of a standard-length completed session is a proxy.
        if not 15 * 60 + 59 <= (t.hour * 60 + t.minute) <= 16 * 60:
            continue
        closes[t.date()] = (t, float(value))
    if not closes:
        return None, None, None
    dates = sorted(closes)
    usable = [d for d in dates if d < now_et.date() or now_et.hour * 60 + now_et.minute >= 16 * 60]
    if not usable:
        return None, None, None
    base_date = usable[-1]
    prev = usable[-2] if len(usable) > 1 else None
    return base_date, closes[base_date][1], (closes[prev][1] if prev else None)


def build_quote(ticker, daily, intraday, *, now=None, name=None, expected_session=None) -> dict:
    """한 종목의 최신 시세 + 직전 정규장 종가 대비 등락률. 네트워크 없이 계산만 한다."""
    now_et = _now_et(now)
    quote = {
        "ticker": ticker, "name": name or TICKER_NAMES.get(ticker, ticker),
        "status": "unavailable", "price": None, "price_change_pct": None,
        "regular_close": None, "regular_close_date": None, "regular_change_pct": None,
        "session": "자료 없음", "is_live": False, "age_minutes": None,
        "price_time_kst": None, "price_time_et": None, "session_date": None,
        "session_open": None, "session_high": None, "session_low": None,
        "session_volume": None, "note": "",
    }
    # Check the *raw* final completed session, not the series after NaNs were deleted.
    # Otherwise a missing daily close falsely creates a two-day change and crash alert.
    base_date = base_close = prev_close = None
    baseline_missing = False
    if daily is not None and not daily.empty:
        raw = daily.copy()
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        raw.columns = [str(c).strip().title() for c in raw.columns]
        raw = raw.sort_index()
        completed = [(pd.Timestamp(t).date(), _finite(v)) for t,v in raw["Close"].items()
                     if pd.Timestamp(t).date() < now_et.date()
                     or (pd.Timestamp(t).date() == now_et.date() and now_et.hour*60+now_et.minute >= 16*60)] if "Close" in raw else []
        if completed:
            base_date, base_close = completed[-1]
            if base_close is None or base_close <= 0:
                baseline_missing = True
                base_close = None
            if len(completed)>1:
                prev_close = completed[-2][1]
    if expected_session is not None:
        target = pd.Timestamp(expected_session).date()
        if base_date != target:
            base_date, base_close, prev_close, baseline_missing = target, None, None, True
    intra = _clean(intraday)
    minute_date, minute_close, _ = _baseline_from_intraday(intra, now_et)
    if minute_date is not None and (base_date is None or minute_date > base_date):
        # An entire newer session is missing in the daily feed. Do not promote a minute proxy to official close.
        baseline_missing = True
        base_date, base_close = minute_date, None
    if base_close is None:
        quote["note"] = "직전 확정 정규장 종가 확인 불가 — 등락률·급락 경고 보류."
        quote["regular_close_date"] = base_date.isoformat() if base_date else None

    if intra is not None and len(intra):
        last_ts = pd.Timestamp(intra.index[-1])
        last_ts = last_ts.tz_localize(ET) if last_ts.tzinfo is None else last_ts.tz_convert(ET)
        price = _finite(intra["Close"].iloc[-1])
    else:
        last_ts, price = None, None

    if base_close is not None:
        quote["regular_close"] = round(base_close, 4)
        quote["regular_close_date"] = base_date.isoformat() if base_date else None
        if prev_close:
            quote["regular_change_pct"] = round(100 * (base_close / prev_close - 1), 2)

    if price is None:
        quote.update(
            status=("fallback" if base_close is not None else "unavailable"),
            price=(round(base_close, 4) if base_close else None),
            session=("휴장 · 직전 정규장 종가" if base_close is not None else "자료 없음"),
            note=("장외/야간 체결이 없어 직전 정규장 종가로 대체했습니다."
                  if base_close is not None else "직전 확정 정규장 종가 또는 최신 체결을 확인하지 못했습니다."),
        )
        return quote

    if base_close is None:
        quote.update(status="partial", price=round(price, 4))
    else:
        quote.update(status="ok", price=round(price, 4),
                     price_change_pct=round(100 * (price / base_close - 1), 2))

    session = _current_session_frame(intra)
    high = _finite(session["High"].max()) if "High" in session.columns else None
    low = _finite(session["Low"].min()) if "Low" in session.columns else None
    open_ = _finite(session["Open"].iloc[0]) if "Open" in session.columns else None
    volume = _finite(session["Volume"].sum()) if "Volume" in session.columns else None
    age = (now_et - last_ts).total_seconds() / 60
    quote.update(
        price_time_kst=_kst_text(last_ts),
        price_time_et=last_ts.strftime("%Y-%m-%d %H:%M ET"),
        session_date=last_ts.date().isoformat(),
        session=session_label(last_ts),
        is_live=bool(0 <= age <= FRESH_MINUTES),
        age_minutes=round(age, 1),
        session_open=round(open_, 4) if open_ is not None else None,
        session_high=round(max(v for v in (high, price) if v is not None), 4),
        session_low=round(min(v for v in (low, price) if v is not None), 4),
        session_volume=volume,
    )
    if not quote["is_live"]:
        quote["session"] = f"{quote['session']} 마지막 체결"
        quote["note"] = f"마지막 체결이 {int(age)}분 전이라 '진행 중'으로 보지 않습니다."
    return quote


# --------------------------------------------------------------------------- #
# 조회 (제한 시간 · 실패해도 조용히)
# --------------------------------------------------------------------------- #
def _yf():
    try:
        import yfinance as yf
    except Exception:
        return None
    return yf


def _download(tickers, *, period, interval, prepost, timeout=DOWNLOAD_TIMEOUT_SECONDS):
    yf = _yf()
    if yf is None:
        raise RuntimeError("yfinance 미설치")
    return yf.download(list(tickers), period=period, interval=interval, prepost=prepost,
                       auto_adjust=False, progress=False, threads=False, timeout=timeout)


def _with_deadline(fn, seconds: float):
    """fn을 제한 시간 안에서만 기다린다. 넘기면 TimeoutError — 화면은 계속 뜬다."""
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(fn)
    try:
        return future.result(timeout=seconds)
    finally:
        pool.shutdown(wait=False)


def fetch_quotes(tickers=None, *, downloader=None, now=None, timeout_s: float = TOTAL_TIMEOUT_SECONDS) -> dict:
    """여러 종목의 실시간 시세 묶음. 실패해도 예외를 올리지 않고 상태로 알린다."""
    codes = [t for t in (tickers or [c for c, _ in WATCH_TICKERS])]
    snapshot = {"quotes": {}, "status": "unavailable", "as_of_kst": None,
                "source": QUOTE_SOURCE, "error": None, "requested": codes}
    download = downloader or _download
    try:
        daily, intraday = _with_deadline(
            lambda: (
                download(codes, period="10d", interval="1d", prepost=False),
                download(codes, period="2d", interval="1m", prepost=True),
            ),
            timeout_s,
        )
    except Exception as exc:  # 시간 초과·네트워크 실패 모두 여기로
        snapshot["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
        for code in codes:
            snapshot["quotes"][code] = build_quote(code, None, None, now=now)
            snapshot["quotes"][code]["note"] = "시세 조회 실패 — 직전 정규장 종가도 확인하지 못했습니다."
        return snapshot
    expected_session=None
    recovered={}
    if downloader is None:
        try:
            from market_sessions import latest_closed_session
            from providers import _recover_yahoo_close
            expected_session=latest_closed_session("US",now)
            # Keep the panel responsive; only the three headline ETFs need this extra fallback.
            # Preserve each successful ticker even if another provider call times out.
            from concurrent.futures import wait
            eligible=[c for c in codes if c in TICKER_NAMES]
            if eligible:
                pool=ThreadPoolExecutor(max_workers=len(eligible))
                try:
                    jobs={pool.submit(_recover_yahoo_close,_ticker_frame(daily,c),c,expected_session):c for c in eligible}
                    done,pending=wait(jobs,timeout=10)
                    for job in done:
                        try: recovered[jobs[job]]=job.result()
                        except Exception: pass
                    for job in pending: job.cancel()
                finally:
                    pool.shutdown(wait=False,cancel_futures=True)
        except Exception:
            recovered={}
    for code in codes:
        try:
            day_frame, repaired = recovered.get(code,(_ticker_frame(daily,code),False))
            snapshot["quotes"][code] = build_quote(
                code, day_frame, _ticker_frame(intraday, code), now=now,expected_session=expected_session)
            if repaired:
                snapshot["quotes"][code]["note"] += " · 같은 거래일 확정 정규장 종가 확인"
                snapshot["quotes"][code]["close_verified_by"]="Yahoo final regular quote"

        except Exception as exc:
            snapshot["quotes"][code] = build_quote(code, None, None, now=now)
            snapshot["quotes"][code]["note"] = f"시세 해석 오류: {type(exc).__name__}"
    live = [q for q in snapshot["quotes"].values() if q["status"] == "ok"]
    fallback = [q for q in snapshot["quotes"].values() if q["price"] is not None]
    snapshot["status"] = "ok" if live else ("fallback" if fallback else "unavailable")
    stamps = [q["price_time_kst"] for q in snapshot["quotes"].values() if q.get("price_time_kst")]
    snapshot["as_of_kst"] = max(stamps) if stamps else None
    return snapshot


def apply_verified_regular_closes(snapshot, live, *, now=None):
    """Use an independently captured exact-session daily close only when live feed lacks it.
    Never replace current trade price, mix dates, or infer unavailable numbers.
    """
    from market_sessions import latest_closed_session
    try:
        expected=latest_closed_session("US",now)
        src=((live or {}).get("price_sources") or {}).get("SOXL") or {}
        cohort=((live or {}).get("cohorts") or {}).get("SOXL") or {}
        close=_finite(src.get("close"))
        if (not expected or src.get("last")!=expected or cohort.get("signal_bar_date")!=expected
                or not src.get("source") or close is None or close<=0):
            return snapshot
        result=dict(snapshot or {})
        quotes=dict(result.get("quotes") or {})
        q=dict(quotes.get("SOXL") or build_quote("SOXL",None,None,now=now,expected_session=expected))
        if q.get("regular_close_date")==expected and _finite(q.get("regular_close")) is not None and q["regular_close"]>0:
            return snapshot
        q.update(regular_close=round(close,4),regular_close_date=expected,
                 regular_change_pct=None,close_verified_by="validated daily snapshot",
                 note="최신 거래일 종가 · 장마감 분석 자료에서 확인")
        # Only a separately observed trade can support a change calculation.
        trade=_finite(q.get("price"))
        if q.get("price_time_et") and trade is not None and trade>0:
            q["status"]="ok"
            q["price_change_pct"]=round(100*(trade/close-1),2)
        else:
            q.update(price=None,price_change_pct=None,is_live=False,status="fallback")
        quotes["SOXL"]=q
        result["quotes"]=quotes
        return result
    except Exception:
        return snapshot


def empty_snapshot(error: str = "") -> dict:
    """조회를 아예 못 했을 때 쓰는 빈 묶음(화면이 깨지지 않게)."""
    return {"quotes": {}, "status": "unavailable", "as_of_kst": None,
            "source": QUOTE_SOURCE, "error": error or "조회 전", "requested": []}


# --------------------------------------------------------------------------- #
# 야간 급락 경고
# --------------------------------------------------------------------------- #
def night_alert(quotes, *, now=None) -> dict:
    """미국 야간 급락 경고. '지금 진행 중'인 값으로만 켠다(오래된 값은 참고 문구만)."""
    quotes = quotes or {}
    reasons, stale = [], []
    for code in ("QQQ", "QLD", "SOXL"):
        quote = quotes.get(code) or {}
        pct = _finite(quote.get("price_change_pct"))
        if pct is None:
            continue
        threshold = CRASH_PCT if code == "QQQ" else LEVERAGED_CRASH_PCT.get(code, CRASH_PCT)
        if pct > threshold:
            continue
        entry = {"ticker": code, "pct": pct, "threshold": threshold,
                 "session": quote.get("session"), "kst": quote.get("price_time_kst"),
                 "note": "" if code == "QQQ" else LEVERAGED_NOTE.get(code, "")}
        if quote.get("is_live"):
            reasons.append(entry)
        else:
            stale.append(entry)
    alert = {"active": bool(reasons), "headline": "", "detail": "", "reasons": reasons,
             "stale_text": "", "as_of_kst": (max((r["kst"] or "" for r in reasons), default="") or None)}
    if alert["active"]:
        marks = ", ".join(f"{r['ticker']} {r['pct']:+.2f}%" for r in reasons)
        alert["headline"] = f"⚠️ 미국 야간장 급락 중 ({marks}) — 국내 매수 진입 주의"
        first = reasons[0]
        bits = [f"직전 정규장 종가 대비 · {first['session']} · 기준 {first['kst']} KST"]
        bits += [f"{r['ticker']} {r['pct']:+.2f}% ({r['session']})" for r in reasons[1:]]
        notes = [r["note"] for r in reasons if r["note"]]
        if notes:
            bits.append(" / ".join(notes))
        alert["detail"] = " · ".join(bits)
    if stale:
        r = stale[0]
        alert["stale_text"] = (
            f"마지막 미국 세션에서 {r['ticker']} {r['pct']:+.2f}%였습니다"
            f"(기준 {r['kst']} KST). 지금 진행 중인 세션 시세는 확인되지 않아 경고를 켜지 않았습니다.")
    return alert


# --------------------------------------------------------------------------- #
# 나스닥100 연구 실시간 재계산
# --------------------------------------------------------------------------- #
def updated_frame(frame, quote):
    """일봉 프레임의 마지막 봉을 실시간 가격으로 바꿔 끼운 사본을 만든다(원본 유지).

    - 실시간 체결일이 일봉 마지막 날보다 뒤면 새 봉을 덧붙인다(장 시작 전·야간).
    - 같은 날이면 그 봉의 종가(고가·저가·거래량)를 실시간 값으로 덮는다.
    - 가격이 없으면 원본을 그대로 돌려준다(추정 금지).
    """
    if frame is None or quote is None:
        return frame
    try:
        if frame.empty:
            return frame
    except Exception:
        return frame
    price = _finite(quote.get("price"))
    if price is None or price <= 0:
        return frame
    session_date = quote.get("session_date")
    if not session_date:
        return frame
    out = frame.copy()
    for col in ("Open", "High", "Low", "Close", "Volume"):
        if col not in out.columns:
            out[col] = 0.0 if col == "Volume" else price
    last_index = pd.Timestamp(out.index[-1])
    last_day = last_index.date()
    try:
        session_day = pd.Timestamp(session_date).date()
    except Exception:
        return frame
    high = _finite(quote.get("session_high")) or price
    low = _finite(quote.get("session_low")) or price
    high, low = max(high, price), min(low, price)
    open_ = _finite(quote.get("session_open")) or price
    volume = _finite(quote.get("session_volume"))
    if session_day > last_day:
        stamp = pd.Timestamp(session_day)
        if last_index.tzinfo is not None:
            stamp = stamp.tz_localize(last_index.tzinfo)
        out.loc[stamp] = {"Open": open_, "High": high, "Low": low,
                          "Close": price, "Volume": volume if volume else 0.0}
        out = out.sort_index()
    elif session_day == last_day:
        row = out.index[-1]
        prev_high = _finite(out.at[row, "High"])
        prev_low = _finite(out.at[row, "Low"])
        out.at[row, "Close"] = price
        out.at[row, "High"] = max(v for v in (price, prev_high, high) if v is not None)
        out.at[row, "Low"] = min(v for v in (price, prev_low, low) if v is not None)
        prev_volume = _finite(out.at[row, "Volume"])
        if volume:
            out.at[row, "Volume"] = max(volume, prev_volume or 0.0)
    return out


def index_row(frame, quote=None) -> dict:
    """QQQ 지수 피처의 마지막 행. 실시간 QQQ 가격을 넣으면 그 가격 기준으로 다시 계산한다."""
    live = updated_frame(frame, quote) if quote else frame
    if live is None or len(live) < 200:
        return {}
    features = research.index_features(live)
    last = features.iloc[-1]
    row = {key: value for key in features.columns
           if (value := _finite(last[key])) is not None}
    row["bar_date"] = str(pd.Timestamp(live.index[-1]).date())
    return row


def live_index_row(quote=None, *, bundle=None) -> dict:
    """화면용 QQQ 지수 행. 실시간 시세가 있으면 그 가격으로 다시 계산한다."""
    try:
        if bundle is None:
            from providers import get_market_series_bundle
            bundle, _diag = get_market_series_bundle(start_date=research.SAMPLE_START)
        frame = (bundle or {}).get(us_research_badge.INDEX_KEY)
    except Exception:
        return {}
    try:
        return index_row(frame, quote)
    except Exception:
        return {}


def live_verdict(frame, quote, idx_row) -> dict:
    """한 종목의 연구 판정을 실시간 가격으로 다시 계산한다.

    돌려주는 값은 `us_research_badge.classify`와 같고, `live_*` 키에 실시간 값과 시각을 덧붙인다.
    """
    live_frame = updated_frame(frame, quote)
    verdict = us_research_badge.classify(live_frame, idx_row, (quote or {}).get("ticker", ""))
    verdict = dict(verdict)
    verdict["live_price"] = (quote or {}).get("price")
    verdict["live_pct"] = (quote or {}).get("price_change_pct")
    verdict["live_time_kst"] = (quote or {}).get("price_time_kst")
    verdict["live_session"] = (quote or {}).get("session")
    return verdict


def live_label(verdict) -> str:
    """실시간 재계산 결과를 표에 넣을 짧은 문구로."""
    state = verdict.get("state") or us_research_badge.NO_DATA
    pct = _finite(verdict.get("live_pct"))
    pool = f"{pct:+.2f}%" if pct is not None else "등락률 없음"
    mark = "🟢" if state == us_research_badge.PASSED else "⚪"
    reason = verdict.get("reason") or ""
    return f"{mark} {state} · 야간 {pool}" + (f" · {reason}" if reason and state != us_research_badge.PASSED else "")


def research_rows(codes, *, stocks, quotes, idx_row, limit: int = MAX_RESEARCH_CODES) -> list:
    """선별 종목들의 실시간 재계산 결과 목록(표에 그릴 dict들)."""
    rows = []
    for code in list(dict.fromkeys(codes))[:limit]:
        frame = (stocks or {}).get(code)
        quote = (quotes or {}).get(code)
        if quote is None:
            rows.append({"코드": code, "실시간 가격": None, "야간 등락 %": None,
                         "기준 시각(KST)": None, "실시간 연구 판정": "실시간 시세 없음"})
            continue
        try:
            verdict = live_verdict(frame, quote, idx_row)
        except Exception as exc:
            rows.append({"코드": code, "실시간 가격": quote.get("price"),
                         "야간 등락 %": quote.get("price_change_pct"),
                         "기준 시각(KST)": quote.get("price_time_kst"),
                         "실시간 연구 판정": f"재계산 오류({type(exc).__name__})"})
            continue
        rows.append({"코드": code, "실시간 가격": quote.get("price"),
                     "야간 등락 %": quote.get("price_change_pct"),
                     "기준 시각(KST)": quote.get("price_time_kst"),
                     "실시간 연구 판정": live_label(verdict)})
    return rows


# --------------------------------------------------------------------------- #
# 화면
# --------------------------------------------------------------------------- #
def _pct_text(value) -> str:
    value = _finite(value)
    return "—" if value is None else f"{value:+.2f}%"


def quote_line(quote) -> str:
    if not quote or quote.get("price") is None:
        return f"{quote.get('ticker', '—') if quote else '—'} —"
    pct = _pct_text(quote.get("price_change_pct"))
    return f"{quote['ticker']} {quote['price']:,.2f} ({pct})"


def headline(snapshot) -> str:
    """접힌 패널 제목에 붙는 한 줄 요약 — 등락률만 남긴다."""
    quotes = (snapshot or {}).get("quotes") or {}
    if not any((quotes.get(code) or {}).get("price") is not None for code, _ in WATCH_TICKERS):
        return ""
    parts = [f"{code} {_pct_text((quotes.get(code) or {}).get('price_change_pct'))}"
             for code, _ in WATCH_TICKERS]
    session = next((q.get("session") for q in quotes.values() if q.get("price") is not None), "")
    kst = (snapshot or {}).get("as_of_kst")
    tail = ""
    if session:
        tail += f" · {session}"
    if kst:
        tail += f" · {kst} KST"
    return " — " + " · ".join(parts) + tail


def quote_table(quotes) -> pd.DataFrame:
    rows = []
    for code, label in WATCH_TICKERS:
        quote = (quotes or {}).get(code) or {"ticker": code, "name": label}
        rows.append({
            "티커": code,
            "상품": label,
            "현재가(USD)": quote.get("price"),
            "직전 정규장 종가 대비 %": quote.get("price_change_pct"),
            "직전 정규장 등락 %": quote.get("regular_change_pct"),
            "세션": quote.get("session"),
            "기준 시각(KST)": quote.get("price_time_kst"),
            "정규장 종가": quote.get("regular_close"),
            "정규장 종가일": quote.get("regular_close_date"),
            "상태": quote.get("status"),
        })
    return pd.DataFrame(rows)


def render_panel(st, snapshot, alert=None):
    """화면 상단(🧭 B+D+E 바로 아래)의 미국장 시세 패널."""
    snapshot = snapshot or empty_snapshot()
    with st.expander("🇺🇸 미국장 실시간 시세 · 야간/장외 포함" + headline(snapshot), expanded=False):
        if (alert or {}).get("active"):
            st.error(alert["headline"] + "\n\n" + alert["detail"])
        table = quote_table(snapshot.get("quotes"))
        st.dataframe(table, hide_index=True, use_container_width=True)
        st.caption("등락률은 직전 정규장 종가(마지막으로 끝난 16:00 ET 종가) 대비입니다. "
                   "값은 확정 종가가 아니라 장중·장외 체결가이며, 출처는 " + QUOTE_SOURCE + "입니다.")
        if snapshot.get("error"):
            st.caption(f"시세 조회 실패: {snapshot['error']} — 직전 정규장 종가 기준으로만 표시합니다.")
        for code, _ in WATCH_TICKERS:
            note = ((snapshot.get("quotes") or {}).get(code) or {}).get("note")
            if note:
                st.caption(f"{code}: {note}")
        if (alert or {}).get("stale_text") and not (alert or {}).get("active"):
            st.caption(alert["stale_text"])
        st.caption(f"급락 경고 기준: QQQ ≤ {CRASH_PCT:.1f}% · QLD ≤ {LEVERAGED_CRASH_PCT['QLD']:.1f}%"
                   f"(나스닥100 -3% 상당) · SOXL ≤ {LEVERAGED_CRASH_PCT['SOXL']:.1f}%(반도체 -3% 상당). "
                   f"마지막 체결이 {FRESH_MINUTES}분을 넘으면 경고를 켜지 않습니다.")


def render_banner(st, alert):
    """🧭 B+D+E 실전 필터 위의 급락 경고 배너. 진행 중인 급락일 때만 뜬다."""
    if (alert or {}).get("active"):
        st.error(alert["headline"] + "\n\n" + alert["detail"])


def render_research_live(st, rows, *, note=None):
    """나스닥100 표 위의 '실시간 재계산' 작은 표."""
    st.markdown("**🕒 나스닥100 연구 기준 실시간 재계산 (야간·장외 가격 반영)**")
    if not rows:
        st.caption(note or "실시간 재계산 대상이 없습니다(연구 기준 통과 종목 0개).")
        return
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    if note:
        st.caption(note)
    st.caption("확정 일봉이 아니라 장중·장외 임시 봉으로 다시 계산한 값입니다. 표의 🟢 매수(연구) 배지는 "
               "확정 일봉 기준 그대로이며, 이 재계산은 매매 신호가 아닙니다.")
