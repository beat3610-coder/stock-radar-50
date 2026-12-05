"""미국 야간장 시세 확인 도구 (2026-12-07 23시간 거래 첫날 점검용).

Usage:
    python tools/us_live_probe.py [--codes QQQ QLD SOXL] [--days 5]

무엇을 보여 주나
- 지금 QQQ·QLD·SOXL의 최신 체결가, 직전 정규장 종가 대비 등락률, 세션 이름, 기준 시각(KST).
- 최근 5거래일 1분봉에서 **20:00~04:00 ET(야간장) 구간 봉이 실제로 오는지** 시간대별 개수.
  이 값이 0이면 Yahoo(yfinance)가 야간 세션 가격을 아직 주지 않는 것이고, 화면은 직전 정규장
  종가로 폴백한다.
- 급락 경고 판정(켜짐/꺼짐)과 이유.

이 도구는 읽기만 한다. 어떤 값도 저장하거나 화면에 반영하지 않는다.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import us_live_quotes as U  # noqa: E402


def session_bars(code):
    """최근 5거래일 1분봉을 시간대별로 세어 야간(20:00~04:00 ET) 봉이 오는지 확인한다."""
    yf = U._yf()
    if yf is None:
        return None, "yfinance 미설치"
    data = yf.download([code], period="5d", interval="1m", prepost=True,
                       auto_adjust=False, progress=False, threads=False, timeout=20)
    frame = U._clean(U._ticker_frame(data, code))
    if frame is None:
        return None, "분봉 없음"
    index = frame.index.tz_convert(U.ET)
    buckets = {
        "프리마켓 04:00~09:30": ((index.hour * 60 + index.minute) >= 240) & ((index.hour * 60 + index.minute) < 570),
        "정규장 09:30~16:00": ((index.hour * 60 + index.minute) >= 570) & ((index.hour * 60 + index.minute) < 960),
        "애프터아워 16:00~20:00": ((index.hour * 60 + index.minute) >= 960) & ((index.hour * 60 + index.minute) < 1200),
        "야간(장외) 20:00~04:00": ((index.hour * 60 + index.minute) >= 1200) | ((index.hour * 60 + index.minute) < 240),
    }
    counts = {label: int(mask.sum()) for label, mask in buckets.items()}
    last = index.max()
    return counts, f"마지막 봉 {last.strftime('%Y-%m-%d %H:%M ET')}"


def main(argv=None):
    parser = argparse.ArgumentParser(description="미국 야간장 시세·경고 판정 확인")
    parser.add_argument("--codes", nargs="*", default=[c for c, _ in U.WATCH_TICKERS])
    parser.add_argument("--days", type=int, default=5)
    args = parser.parse_args(argv)

    snapshot = U.fetch_quotes(args.codes)
    print(f"조회 상태: {snapshot['status']} · 기준 {snapshot['as_of_kst']} KST · 오류 {snapshot['error']}")
    for code in args.codes:
        quote = snapshot["quotes"].get(code) or {}
        print(f"- {code}: {quote.get('price')} ({U._pct_text(quote.get('price_change_pct'))}) "
              f"· {quote.get('session')} · {quote.get('price_time_kst')} KST · 상태 {quote.get('status')}"
              + (f" · {quote['note']}" if quote.get("note") else ""))
    alert = U.night_alert(snapshot["quotes"])
    print("급락 경고:", alert["headline"] or "꺼짐", ("/ " + alert["stale_text"]) if alert["stale_text"] else "")
    print("\n[세션별 1분봉 개수 · 최근 5거래일]")
    for code in args.codes:
        counts, note = session_bars(code)
        if counts is None:
            print(f"- {code}: {note}")
            continue
        print(f"- {code}: " + " · ".join(f"{k} {v:,}" for k, v in counts.items()) + f" ({note})")
    print("\n야간(장외) 봉이 0이면 Yahoo가 야간 세션 가격을 아직 주지 않는 것입니다. "
          "그때 화면은 직전 정규장 종가로 안전하게 폴백합니다.")


if __name__ == "__main__":
    main()
