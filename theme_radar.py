"""🔥 테마·거래대금 급등주 레이더 — 장중 수급·테마 스캐너 (별도 모듈).

기존 200종목 `🟢 매수` 모델(B+D+E + S+ 4조건)과 **완전히 분리**된 장중 레이더다.
같은 표·배지·용어를 쓰지 않고, 별도 데이터 파일만 읽고 쓴다.

  python theme_radar.py --build-universe   # 평일 08:35: 전일 종가 기준 유니버스 통계 갱신
  python theme_radar.py --scan             # 평일 09:25: 장중 급등주 스캔(알림·웹 탭용 JSON)
  python theme_radar.py --scan --notify    # 스캔 후 콘솔에 알림 문안까지 출력

산출 파일
  data/theme-radar-universe.json  종목별 직전 종가·20일 평균 거래량·20일 고점·최근 5일 최대상승률
  data/theme-radar-latest.json    최근 스캔 결과(A안 초입 돌파 / C안 3~5일 보유 해당 / B안 단기 모멘텀)

설계: `reports/theme-radar/RADAR-DESIGN.md` (2026-12-09). 핵심 원칙 두 가지.
1) 등락률을 FDR `StockListing`의 `ChagesRatio`로 읽지 않는다 — 940종목 중 12.8%에서 일봉
   종가 계산과 1%p 이상 어긋난다(이랜시스 표기 +22.2% vs 실제 +18.1%). 항상
   `현재가 ÷ 직전 거래일 종가`로 직접 계산한다.
2) 장중에는 1,500종목 일봉을 다시 받지 않는다 — 20일 통계는 하루 한 번(08:35)만 계산해
   두고, 장중 스캔은 `StockListing` 1회 + 유니버스 조인으로 3~5초에 끝낸다.

이 모듈은 네트워크를 쓰지 않는 순수 함수(`select_universe`·`scan`)를 분리해 두었고,
앱 화면(`theme_radar_panel.py`)은 JSON 파일만 읽으므로 FinanceDataReader 없이도 뜬다.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

KST = timezone(timedelta(hours=9))
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
UNIVERSE_FILE = DATA_DIR / "theme-radar-universe.json"
LATEST_FILE = DATA_DIR / "theme-radar-latest.json"

# ── 설계 파라미터 (2026-12-09 백테스트·장중 실측에서 확정) ──────────────────
CAP_MIN_EOK = 700        # 시가총액 하한(억 원) — 1,500억이면 오늘 급등주의 절반을 놓친다
AMT_MIN_EOK = 100        # 당일 거래대금 하한(억 원)
VOL_MULT = 5.0           # 20일 평균 거래량 대비 배수(A·C안) — 09:25엔 하루 환산값으로 비교
RET_A = (0.04, 0.18)     # A안(초입 돌파형) 등락률 구간
RET_C = (0.04, 0.10)     # C안(초입·3~5일 보유형) 등락률 구간 — A안의 부분집합
RET_B = (0.07, 0.22)     # B안(단기 수급 모멘텀형) 등락률 구간
UPPER_MAX = 0.35         # 윗꼬리 최대 비율(과열 제외)
AMT_RANK_B = 50          # B안 당일 거래대금 상위 순위
FIRST_SURGE = 0.07       # 첫 급등: 직전 5거래일 최대 상승률 < 7%
STOP_LOSS = -0.05        # 표에 적는 참고 손절선
SESSION_MINUTES = 390    # 정규장 09:00~15:30
UNIVERSE_LOOKBACK_DAYS = 140
MIN_BARS = 25

EXCLUDE_DEPT = ("SPAC", "관리종목", "투자주의")


# ── 유니버스 ────────────────────────────────────────────────────────────────
def select_universe(listing: pd.DataFrame) -> pd.DataFrame:
    """KOSPI+KOSDAQ 일반주(우선주·스팩·관리/투자주의환기·ETF 제외) 중 시총 700억↑."""
    if listing is None or listing.empty:
        return pd.DataFrame(columns=["Code", "Name", "Market", "Marcap", "Stocks", "Close"])
    frame = listing.copy()
    frame["Code"] = frame["Code"].astype(str).str.zfill(6)
    frame = frame[frame["Market"].isin(["KOSPI", "KOSDAQ"])]
    frame = frame[frame["Code"].str[-1] == "0"]          # 우선주(끝자리 ≠ 0) 제외
    dept = frame["Dept"].fillna("") if "Dept" in frame else pd.Series("", index=frame.index)
    name = frame["Name"].fillna("")
    frame = frame[~(dept.str.contains("|".join(EXCLUDE_DEPT)) | name.str.contains("스팩"))]
    marcap = pd.to_numeric(frame["Marcap"], errors="coerce")
    frame = frame[marcap >= CAP_MIN_EOK * 1e8]
    return frame.reset_index(drop=True)


def _history_stats(history: pd.DataFrame, build_date: date) -> dict | None:
    """일봉 히스토리에서 레이더가 쓰는 전일 종가 기준 통계만 뽑는다.

    당일 봉은 장중 부분 데이터이므로 반드시 잘라낸다(전일 종가·신고가 왜곡 방지).
    """
    if history is None or history.empty:
        return None
    frame = history.copy()
    if not isinstance(frame.index, pd.DatetimeIndex):
        if "Date" not in frame.columns:
            return None
        frame["Date"] = pd.to_datetime(frame["Date"])
        frame = frame.set_index("Date")
    frame.index = pd.to_datetime(frame.index)
    frame = frame[frame.index.date < build_date]
    frame = frame.dropna(subset=["Close"])
    if len(frame) < MIN_BARS:
        return None
    close = pd.to_numeric(frame["Close"], errors="coerce")
    volume = pd.to_numeric(frame["Volume"], errors="coerce").fillna(0)
    high = pd.to_numeric(frame["High"], errors="coerce").fillna(close)
    amount = close * volume
    rets = close.pct_change().tail(5)
    prev_ret = close.pct_change().iloc[-1] if len(close) >= 2 else None
    return {
        "hist_through": frame.index[-1].date().isoformat(),
        "prev_close": int(close.iloc[-1]),
        "vol_avg20": round(float(volume.tail(20).mean()), 1),
        "amt_avg20_eok": round(float(amount.tail(20).mean()) / 1e8, 1),
        "last_amount_eok": round(float(amount.iloc[-1]) / 1e8, 1),
        "last_ret_pct": round(float(prev_ret) * 100, 2) if prev_ret == prev_ret else None,
        "last_vol_mult": round(float(volume.iloc[-1] / volume.tail(20).mean()), 2)
        if float(volume.tail(20).mean()) else None,
        "high20": int(high.tail(20).max()),
        "ma20": int(round(close.tail(20).mean())),
        "max_ret5": round(float(rets.max()) if rets.notna().any() else 0.0, 4),
        "bars": int(len(frame)),
    }


def _fetch_history(code: str, start: date, end: date, cache_dir: Path | None):
    path = None
    if cache_dir is not None:
        path = Path(cache_dir) / f"{code}.csv"
        if path.exists():
            try:
                cached = pd.read_csv(path)
                if len(cached) >= MIN_BARS:
                    return cached
            except Exception:
                pass
    import FinanceDataReader as fdr
    last_error = None
    for attempt in range(3):
        try:
            history = fdr.DataReader(code, start.isoformat(), end.isoformat())
            if history is not None and not history.empty:
                if path is not None:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    history.to_csv(path, index_label="Date")
                return history
        except Exception as exc:  # noqa: BLE001 - 공급자 오류는 건너뛰고 집계에 남긴다
            last_error = type(exc).__name__
            time.sleep(0.8 * (attempt + 1))
    if last_error:
        raise RuntimeError(last_error)
    return None


def build_universe(cache_dir=None, workers: int = 8, limit: int | None = None,
                   verbose: bool = True) -> dict:
    """전일 종가 기준 유니버스 통계를 만들어 `data/theme-radar-universe.json`에 저장한다."""
    import FinanceDataReader as fdr

    started = time.time()
    now = datetime.now(KST)
    today = now.date()
    listing = fdr.StockListing("KRX")
    universe = select_universe(listing)
    if limit:
        universe = universe.head(int(limit))
    start = today - timedelta(days=UNIVERSE_LOOKBACK_DAYS)

    items: dict[str, dict] = {}
    failures: dict[str, int] = {}

    def work(row):
        code = row["Code"]
        try:
            history = _fetch_history(code, start, today, cache_dir)
            stats = _history_stats(history, today)
        except Exception as exc:  # noqa: BLE001
            return code, None, type(exc).__name__
        if stats is None:
            return code, None, "short_history"
        stats.update({
            "name": row["Name"],
            "market": row["Market"],
            "marcap_eok": round(float(row["Marcap"]) / 1e8, 0) if pd.notna(row["Marcap"]) else None,
            "shares": int(row["Stocks"]) if pd.notna(row.get("Stocks")) else None,
        })
        return code, stats, None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (code, stats, error) in enumerate(pool.map(work, universe.to_dict("records")), 1):
            if stats is not None:
                items[code] = stats
            elif error:
                failures[error] = failures.get(error, 0) + 1
            if verbose and i % 250 == 0:
                print(f"  {i}/{len(universe)} · {time.time() - started:.0f}s · 실패 {sum(failures.values())}",
                      flush=True)

    hist_dates = [v["hist_through"] for v in items.values()]
    payload = {
        "built_at": now.isoformat(timespec="seconds"),
        "hist_through": max(hist_dates) if hist_dates else None,
        "params": {
            "cap_min_eok": CAP_MIN_EOK, "amt_min_eok": AMT_MIN_EOK, "vol_mult": VOL_MULT,
            "ret_a": list(RET_A), "ret_c": list(RET_C), "ret_b": list(RET_B),
            "upper_max": UPPER_MAX, "amt_rank_b": AMT_RANK_B, "first_surge": FIRST_SURGE,
        },
        "count": len(items),
        "scanned_listing_rows": int(len(listing)),
        "universe_rows": int(len(universe)),
        "failures": failures,
        "elapsed_seconds": round(time.time() - started, 1),
        "items": items,
    }
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    UNIVERSE_FILE.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                             encoding="utf-8")
    if verbose:
        print(f"유니버스 {len(items)}종목 → {UNIVERSE_FILE} "
              f"(히스토리 기준일 {payload['hist_through']}, {payload['elapsed_seconds']:.0f}s, "
              f"실패 {failures or '없음'})")
    return payload


# ── 장중 스캔 ───────────────────────────────────────────────────────────────
def _elapsed_minutes(now: datetime) -> float:
    open_at = now.replace(hour=9, minute=0, second=0, microsecond=0)
    close_at = now.replace(hour=15, minute=30, second=0, microsecond=0)
    if now < open_at:
        return 1.0
    if now >= close_at:
        return float(SESSION_MINUTES)
    return max((now - open_at).total_seconds() / 60.0, 1.0)


def market_session(now: datetime) -> str:
    if now.weekday() >= 5:
        return "휴장(주말)"
    open_at = now.replace(hour=9, minute=0, second=0, microsecond=0)
    close_at = now.replace(hour=15, minute=30, second=0, microsecond=0)
    if now < open_at:
        return "장전"
    if now >= close_at:
        return "장마감(종가 기준)"
    return "장중"


def _row_reason(amt_eok, mult, high_break, first_surge, amt_rank=None) -> str:
    parts = [f"거래대금 {int(amt_eok):,}억"]
    if amt_rank is not None:
        parts.append(f"거래대금 {int(amt_rank)}위")
    parts.append(f"20일평균 대비 {mult:.1f}배")
    if high_break:
        parts.append("20일 신고가 돌파")
    parts.append("첫 급등" if first_surge else "연속 급등")
    return " · ".join(parts)


def scan(universe: dict, snapshot: pd.DataFrame, now: datetime | None = None) -> dict:
    """유니버스 통계 + 현재 시세 스냅샷으로 A/C/B 후보를 고른다(네트워크 없음)."""
    now = now or datetime.now(KST)
    elapsed = _elapsed_minutes(now)
    items = (universe or {}).get("items") or {}
    if snapshot is None or snapshot.empty or not items:
        return {
            "scanned_at": now.isoformat(timespec="seconds"),
            "session": market_session(now),
            "elapsed_minutes": round(elapsed, 0),
            "universe_hist_through": (universe or {}).get("hist_through"),
            "universe_count": len(items),
            "candidates": 0,
            "A": [], "B": [],
            "notes": "유니버스 또는 시세 스냅샷이 비어 있습니다.",
        }

    snap = snapshot.copy()
    snap["Code"] = snap["Code"].astype(str).str.zfill(6)
    snap = snap.drop_duplicates(subset=["Code"]).set_index("Code")

    rows = []
    for code, stat in items.items():
        if code not in snap.index:
            continue
        quote = snap.loc[code]
        prev = stat.get("prev_close") or 0
        px = quote.get("Close")
        volume = quote.get("Volume")
        if not prev or pd.isna(px) or not px:
            continue
        volume = 0 if pd.isna(volume) else float(volume)
        amount = quote.get("Amount")
        amt = float(amount) if amount is not None and not pd.isna(amount) and float(amount) > 0 \
            else float(px) * volume
        amount_eok = amt / 1e8
        marcap_eok = float(px) * (stat.get("shares") or 0) / 1e8
        ret = float(px) / float(prev) - 1
        vol_avg20 = stat.get("vol_avg20") or 0
        mult_raw = volume / vol_avg20 if vol_avg20 else 0.0
        mult = mult_raw * (SESSION_MINUTES / elapsed)       # 09:25엔 하루 환산 배수로 비교
        high20 = stat.get("high20") or 0
        open_px = quote.get("Open")
        high_px = quote.get("High")
        low_px = quote.get("Low")
        upper = None
        if high_px and low_px and high_px > low_px and not pd.isna(high_px) and not pd.isna(low_px):
            top = max(float(open_px or px), float(px))
            upper = max((float(high_px) - top) / (float(high_px) - float(low_px)), 0.0)
        max_ret5 = stat.get("max_ret5") or 0.0
        rows.append({
            "code": code,
            "name": stat.get("name"),
            "market": stat.get("market"),
            "price": int(round(float(px))),
            "prev_close": int(prev),
            "change_pct": round(ret * 100, 2),
            "amount_eok": round(amount_eok, 0),
            "volume": int(volume),
            "vol_mult": round(mult, 1),
            "vol_mult_raw": round(mult_raw, 1),
            "marcap_eok": round(marcap_eok, 0),
            "high20": int(high20) if high20 else None,
            "high_break": bool(high20 and float(px) >= float(high20)),
            "upper_tail": round(upper, 2) if upper is not None else None,
            "bullish": bool(open_px is None or pd.isna(open_px) or float(px) >= float(open_px)),
            "max_ret5": round(float(max_ret5) * 100, 2),
            "first_surge": bool(max_ret5 < FIRST_SURGE),
            "stop_price": int(round(float(px) * (1 + STOP_LOSS))),
        })

    if not rows:
        return {
            "scanned_at": now.isoformat(timespec="seconds"), "session": market_session(now),
            "elapsed_minutes": round(elapsed, 0),
            "universe_hist_through": universe.get("hist_through"),
            "universe_count": len(items), "candidates": 0, "A": [], "B": [],
            "notes": "유니버스 종목과 시세 스냅샷이 겹치지 않았습니다.",
        }

    frame = pd.DataFrame(rows)
    frame["amt_rank"] = frame["amount_eok"].rank(ascending=False, method="min").astype(int)
    base = frame[(frame["marcap_eok"] >= CAP_MIN_EOK) & (frame["amount_eok"] >= AMT_MIN_EOK)]

    green = (base["change_pct"].between(RET_A[0] * 100, RET_A[1] * 100)
             & (base["vol_mult"] >= VOL_MULT) & base["high_break"]
             & (base["upper_tail"].fillna(1) <= UPPER_MAX) & base["bullish"])
    a = base[green].copy()
    b = base[base["change_pct"].between(RET_B[0] * 100, RET_B[1] * 100)
             & (base["amt_rank"] <= AMT_RANK_B) & base["first_surge"]].copy()

    a["c_band"] = a["change_pct"].between(RET_C[0] * 100, RET_C[1] * 100)
    for frame_ in (a, b):
        if frame_.empty:
            continue
        frame_["score"] = (
            frame_["amount_eok"].clip(lower=1).apply(lambda v: __import__("math").log10(v)) * 10
            + frame_["vol_mult"].clip(upper=15) * 1.5
            + frame_["high_break"].astype(int) * 8
            + frame_["first_surge"].astype(int) * 6
            - frame_["change_pct"].clip(lower=0) * 0.4
        ).round(1)
        frame_["reason"] = [
            _row_reason(r.amount_eok, r.vol_mult, r.high_break, r.first_surge,
                        r.amt_rank if frame_ is b else None)
            for r in frame_.itertuples()
        ]
        frame_.sort_values(["score", "amount_eok"], ascending=False, inplace=True)

    keep = ["code", "name", "market", "price", "prev_close", "change_pct", "amount_eok",
            "vol_mult", "vol_mult_raw", "marcap_eok", "high20", "high_break", "amt_rank",
            "max_ret5", "first_surge", "stop_price", "score", "reason"]
    a_out = a[[c for c in keep + ["c_band"] if c in a.columns]].to_dict("records") if not a.empty else []
    b_out = b[keep].to_dict("records") if not b.empty else []

    return {
        "scanned_at": now.isoformat(timespec="seconds"),
        "session": market_session(now),
        "elapsed_minutes": round(elapsed, 0),
        "universe_hist_through": universe.get("hist_through"),
        "universe_built_at": universe.get("built_at"),
        "universe_count": len(items),
        "watched": int(len(frame)),
        "pool": int(len(base)),
        "candidates": int(len(a_out) + len(b_out)),
        "A": a_out,
        "B": b_out,
        "params": {
            "cap_min_eok": CAP_MIN_EOK, "amt_min_eok": AMT_MIN_EOK, "vol_mult": VOL_MULT,
            "ret_a": [v * 100 for v in RET_A], "ret_c": [v * 100 for v in RET_C],
            "ret_b": [v * 100 for v in RET_B], "amt_rank_b": AMT_RANK_B,
            "first_surge_max_pct": FIRST_SURGE * 100, "stop_loss_pct": STOP_LOSS * 100,
        },
    }


def scan_now(write: bool = True, universe_file: Path | str = UNIVERSE_FILE) -> dict:
    """현재 시세로 스캔한다. `StockListing` 1회 + 유니버스 조인(3~5초)."""
    import FinanceDataReader as fdr

    universe = json.loads(Path(universe_file).read_text(encoding="utf-8"))
    snapshot = fdr.StockListing("KRX")
    payload = scan(universe, snapshot, now=datetime.now(KST))
    if write:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        LATEST_FILE.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                               encoding="utf-8")
    return payload


# ── 알림 문안 ───────────────────────────────────────────────────────────────
def alert_message(payload: dict, max_items: int = 5) -> str:
    a = payload.get("A") or []
    b = payload.get("B") or []
    if not a and not b:
        return ""
    stamp = str(payload.get("scanned_at", ""))[11:16]
    head = f"🔥 테마 레이더 {stamp} — A(초입) {len(a)}건 · B(모멘텀) {len(b)}건"
    lines = [head]
    for row in a[:max_items]:
        c_mark = " (C·3~5일)" if row.get("c_band") else ""
        lines.append(f"· A {row['name']}({row['code']}) {row['change_pct']:+.1f}% "
                     f"거래대금 {int(row['amount_eok']):,}억 · {row['vol_mult']:.1f}배{c_mark}")
    for row in b[:max_items]:
        lines.append(f"· B {row['name']}({row['code']}) {row['change_pct']:+.1f}% "
                     f"거래대금 {int(row['amount_eok']):,}억 · {int(row['amt_rank'])}위")
    lines.append("참고 손절 −5% · 기존 🟢 매수 모델과 별도")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="테마·거래대금 급등주 레이더")
    parser.add_argument("--build-universe", action="store_true", help="유니버스 통계 갱신")
    parser.add_argument("--scan", action="store_true", help="장중 스캔")
    parser.add_argument("--notify", action="store_true", help="스캔 후 알림 문안 출력")
    parser.add_argument("--cache-dir", default=None, help="일봉 CSV 캐시 디렉터리(재현·테스트용)")
    parser.add_argument("--limit", type=int, default=None, help="유니버스 생성 종목 수 제한(테스트용)")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    if args.build_universe:
        build_universe(cache_dir=args.cache_dir, workers=args.workers, limit=args.limit)
    if args.scan or not args.build_universe:
        payload = scan_now()
        print(f"스캔 {payload['scanned_at'][:16]} ({payload['session']}) · "
              f"감시 {payload.get('universe_count')}종목 · 후보군 {payload.get('pool')}종목 · "
              f"A {len(payload['A'])}건 · B {len(payload['B'])}건")
        for key in ("A", "B"):
            for row in payload[key]:
                print(f"  [{key}] {row['name']}({row['code']}) {row['change_pct']:+.1f}% "
                      f"{int(row['amount_eok'])}억 {row['vol_mult']:.1f}배 · {row['reason']}")
        if args.notify:
            message = alert_message(payload)
            print("\n--- 알림 ---")
            print(message if message else "[silent] 새 후보 없음")


if __name__ == "__main__":
    main()
