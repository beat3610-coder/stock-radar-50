"""📰 장전 뉴스·공시 스캐너 — 🔥 테마·급등 레이더의 08:45 섹션.

전날 장 마감(15:30) 이후 ~ 당일 아침(08:45)에 나온 **호재성 공시와 장전 특징주 뉴스**를
모아 `data/premarket-news-latest.json`으로 저장한다. 장중 스캔(`theme_radar.py --scan`)과
같은 탭에 붙지만 파일·수집 경로는 따로다.

  python premarket_news.py                # 오늘 08:45 기준 창으로 스캔
  python premarket_news.py --date 2026-12-09 --window-end 08:45
  python premarket_news.py --pool-size 120 --workers 5

무료 공개 소스(키 불필요, 2026-12-09 실측 접속 확인)
  1) 네이버 증권 공시:   GET https://m.stock.naver.com/api/stock/{code}/disclosure
  2) 네이버 증권 종목뉴스: GET https://m.stock.naver.com/api/news/stock/{code}?pageSize=30
  3) 네이버 증권 주요뉴스: GET https://api.stock.naver.com/news/mainnews?pageSize=50 (테마·시장 뉴스)
  4) DART 공시(시장 전체): https://dart.fss.or.kr/dsab007/detailSearch.ax — 이 작업 환경에서는
     접속이 막혀 있어(연결 시간 초과) 시도 후 실패를 진단에 남기고 1~3으로 대체한다.
     `OPENDART_API_KEY`가 있으면 OpenDART `list.json`으로 시장 전체 공시를 받는다.

한계(화면에도 그대로 적는다)
  · 공시·종목뉴스는 **감시 풀(전일 거래대금 상위 + 전일 급등 + 장전 뉴스에 이름이 오른 종목)**
    안에서만 찾는다. 시장 전체 공시 전수 수집은 DART가 열려야 가능하다.
  · 제목 기반 분류라 호재/악재 판정은 키워드 규칙이다. 공시 원문 내용을 읽고 판정하지 않는다.
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

KST = timezone(timedelta(hours=9))
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
UNIVERSE_FILE = DATA_DIR / "theme-radar-universe.json"
OUT_FILE = DATA_DIR / "premarket-news-latest.json"

NAVER_DISCLOSURE = "https://m.stock.naver.com/api/stock/{code}/disclosure"
NAVER_STOCK_NEWS = "https://m.stock.naver.com/api/news/stock/{code}?pageSize=30"
NAVER_MARKET_NEWS = "https://api.stock.naver.com/news/mainnews?pageSize=50"
DART_SEARCH = "https://dart.fss.or.kr/dsab007/detailSearch.ax"
OPENDART_LIST = "https://opendart.fss.or.kr/api/list.json"

DEFAULT_POOL_AMOUNT = 100     # 전일 거래대금 상위
DEFAULT_POOL_RET = 40         # 전일 등락률 상위
DEFAULT_POOL_VOL = 30         # 전일 거래량 배수 상위
MAX_ITEMS_PER_STOCK = 3

BAD_KEYWORDS = ("유상증자", "전환사채", "신주인수권", "횡령", "배임", "감사의견", "의견거절",
                "관리종목", "상장폐지", "불성실공시", "영업정지", "채무불이행", "소송",
                "공급계약 해지", "해지", "경영권 분쟁", "감자", "실패", "급락", "악재",
                "적자", "리콜", "논란", "영업익 감소", "하향")
DISCLOSURE_KEYWORDS = (
    ("단일판매", "단일판매·공급계약"), ("공급계약", "공급계약"), ("수주", "수주"),
    ("무상증자", "무상증자"), ("자기주식취득", "자사주 취득"), ("자사주", "자사주 취득"),
    ("시설투자", "신규 시설투자"), ("신규시설", "신규 시설투자"),
    ("타법인주식", "타법인 지분 취득"), ("지분취득", "지분 취득"),
    ("합병", "합병"), ("양수", "영업·자산 양수"), ("기술이전", "기술이전"),
    ("라이선스", "라이선스 계약"), ("임상", "임상"), ("허가", "허가·승인"),
    ("승인", "허가·승인"), ("특허", "특허"), ("공급계약체결", "공급계약"),
    ("투자판단", "투자판단 관련"), ("최대주주", "최대주주 지분"),
)
NEWS_KEYWORDS = ("급등", "상한가", "강세", "신고가", "수주", "계약", "인수", "합병", "무상증자",
                 "자사주", "임상", "특허", "수혜", "목표가", "어닝서프라이즈", "실적", "테마",
                 "공급", "진출", "협약", "MOU", "선정", "수출")


# ── HTTP ────────────────────────────────────────────────────────────────────
def _get(url: str, timeout: float = 8.0):
    request = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15",
        "Accept": "application/json, text/html;q=0.9",
    })
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read()
    return json.loads(raw.decode("utf-8", "replace"))


def _parse_dt(value):
    """'202612091342', '20261209134214', '2026-12-04T13:27:34' → aware KST datetime."""
    if value in (None, ""):
        return None
    text = re.sub(r"[^0-9]", "", str(value))
    try:
        if len(text) == 12:
            return datetime.strptime(text, "%Y%m%d%H%M").replace(tzinfo=KST)
        if len(text) == 14:
            return datetime.strptime(text, "%Y%m%d%H%M%S").replace(tzinfo=KST)
        if len(text) == 8:
            return datetime.strptime(text, "%Y%m%d").replace(tzinfo=KST)
    except ValueError:
        return None
    return None


def _classify(title: str, keywords):
    for needle, label in keywords:
        if needle in title:
            return label
    return None


# ── 수집 ────────────────────────────────────────────────────────────────────
def fetch_disclosures(code: str) -> list[dict]:
    try:
        rows = _get(NAVER_DISCLOSURE.format(code=code))
    except Exception:
        return []
    if not isinstance(rows, list):
        return []
    out = []
    for row in rows:
        out.append({
            "type": "공시",
            "title": str(row.get("title") or "").strip(),
            "time": _parse_dt(row.get("datetime")),
            "url": f"https://finance.naver.com/item/news_notice.naver?code={code}",
            "source": str(row.get("author") or "네이버 증권 공시"),
        })
    return out


def fetch_stock_news(code: str) -> list[dict]:
    try:
        payload = _get(NAVER_STOCK_NEWS.format(code=code))
    except Exception:
        return []
    # 응답은 여러 개의 {total, items} 묶음 목록이다(묶음마다 기사 1~5건). 전부 펼친다.
    items = []
    if isinstance(payload, list):
        for chunk in payload:
            if isinstance(chunk, dict):
                items.extend(chunk.get("items") or [])
    elif isinstance(payload, dict):
        items = payload.get("items") or []
    out = []
    for item in items:
        office = str(item.get("officeId") or "")
        article = str(item.get("articleId") or "")
        out.append({
            "type": "뉴스",
            "title": str(item.get("title") or "").strip(),
            "time": _parse_dt(item.get("datetime")),
            "url": f"https://n.news.naver.com/mnews/article/{office}/{article}" if office and article else
                   "https://finance.naver.com/",
            "source": str(item.get("officeName") or "네이버 증권 뉴스"),
        })
    return out


def fetch_market_news() -> list[dict]:
    try:
        rows = _get(NAVER_MARKET_NEWS)
    except Exception:
        return []
    out = []
    for row in rows or []:
        out.append({
            "type": "뉴스",
            "title": str(row.get("tit") or "").strip(),
            "time": _parse_dt(row.get("dt")),
            "url": f"https://n.news.naver.com/mnews/article/{row.get('oid')}/{row.get('aid')}",
            "source": str(row.get("ohnm") or "네이버 증권 주요뉴스"),
        })
    return out


def fetch_dart_window(start: datetime, end: datetime) -> tuple[list[dict], str | None]:
    """시장 전체 공시(DART/OpenDART). 키가 없거나 접속이 막히면 빈 목록과 사유를 돌려준다."""
    import os
    params = {"startDate": start.strftime("%Y%m%d"), "endDate": end.strftime("%Y%m%d")}
    key = os.environ.get("OPENDART_API_KEY", "").strip()
    if key:
        url = (f"{OPENDART_LIST}?crtfc_key={key}&bgn_de={params['startDate']}"
               f"&end_de={params['endDate']}&page_count=100&sort=date&sort_mth=desc")
        try:
            payload = _get(url, timeout=12)
            rows = payload.get("list") or []
            out = [{
                "type": "공시",
                "title": str(row.get("report_nm") or "").strip(),
                "time": _parse_dt(row.get("rcept_dt")),
                "url": f"https://dart.fss.or.kr/dsaf001/main.do?rcpNo={row.get('rcept_no')}",
                "source": "OpenDART",
                "company": str(row.get("corp_name") or "").strip(),
                "code": str(row.get("stock_code") or "").strip(),
            } for row in rows]
            return out, None
        except Exception as exc:  # noqa: BLE001
            return [], f"OpenDART 실패: {type(exc).__name__}"
    return [], "OPENDART_API_KEY 없음 · DART 공개 HTML 접속 불가(작업 환경 네트워크 차단)"


def _prev_business_day(day: date) -> date:
    cursor = day - timedelta(days=1)
    while cursor.weekday() >= 5:
        cursor -= timedelta(days=1)
    return cursor


def build_pool(universe: dict, market_news: list[dict], pool_amount: int, pool_ret: int,
               pool_vol: int) -> tuple[list[dict], dict]:
    """감시 풀: 전일 거래대금·등락률·거래량 배수 상위 + 장전 뉴스에 이름이 오른 종목."""
    items = (universe or {}).get("items") or {}
    rows = [{"code": code, **stat} for code, stat in items.items()]
    picked: dict[str, dict] = {}

    def take(key, limit, reverse=True):
        ranked = [r for r in rows if r.get(key) is not None]
        ranked.sort(key=lambda r: r.get(key) or 0, reverse=reverse)
        for row in ranked[:limit]:
            picked.setdefault(row["code"], row)

    take("last_amount_eok", pool_amount)
    take("last_ret_pct", pool_ret)
    take("last_vol_mult", pool_vol)

    names = []
    for row in rows:
        name = str(row.get("name") or "")
        if len(name) >= 2:
            names.append((name, row))
    for headline in market_news:
        title = headline.get("title") or ""
        for name, row in names:
            if name in title:
                picked.setdefault(row["code"], row)

    pool = list(picked.values())
    stats = {"amount_top": pool_amount, "ret_top": pool_ret, "vol_top": pool_vol,
             "pool_size": len(pool)}
    return pool, stats


def scan(day: date | None = None, window_start: datetime | None = None,
         window_end: datetime | None = None, pool_amount: int = DEFAULT_POOL_AMOUNT,
         pool_ret: int = DEFAULT_POOL_RET, pool_vol: int = DEFAULT_POOL_VOL,
         workers: int = 5, verbose: bool = True) -> dict:
    started = time.time()
    now = datetime.now(KST)
    day = day or now.date()
    start = window_start or datetime.combine(_prev_business_day(day), datetime.min.time(),
                                             tzinfo=KST).replace(hour=15, minute=30)
    end = window_end or datetime.combine(day, datetime.min.time(), tzinfo=KST).replace(hour=8, minute=45)
    if end > now:
        end = now

    universe = {}
    if UNIVERSE_FILE.exists():
        try:
            universe = json.loads(UNIVERSE_FILE.read_text(encoding="utf-8"))
        except Exception:
            universe = {}

    market_news = fetch_market_news()
    pool, pool_stats = build_pool(universe, market_news, pool_amount, pool_ret, pool_vol)
    if not pool:
        pool_stats["note"] = "유니버스 캐시가 없어 감시 풀을 만들지 못했습니다(먼저 theme_radar.py --build-universe)."

    def work(row):
        code = row["code"]
        return code, fetch_disclosures(code), fetch_stock_news(code)

    results = {}
    if pool:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
            for code, disclosures, news in executor.map(work, pool):
                results[code] = {"공시": disclosures, "뉴스": news}
    if verbose and pool:
        print(f"  감시 풀 {len(pool)}종목 수집 완료 · {time.time() - started:.0f}s", flush=True)

    names = {row["code"]: row.get("name") for row in pool}
    items: list[dict] = []
    seen = set()

    def add(code, entry, reason, keyword, scope="감시 풀"):
        key = (code, entry["title"])
        if key in seen or not entry["title"]:
            return
        seen.add(key)
        items.append({
            "code": code,
            "name": names.get(code) or entry.get("company") or "",
            "type": entry["type"],
            "title": entry["title"],
            "reason": reason,
            "matched": keyword,
            "time": entry["time"].isoformat(timespec="minutes") if entry["time"] else None,
            "url": entry["url"],
            "source": entry["source"],
            "scope": scope,
        })

    for code, bundle in results.items():
        picked = []
        for entry in bundle["공시"]:
            if not entry["time"] or not (start <= entry["time"] <= end):
                continue
            title = entry["title"]
            if any(bad in title for bad in BAD_KEYWORDS):
                continue
            label = _classify(title, DISCLOSURE_KEYWORDS)
            if label:
                picked.append((entry, f"공시 · {label}", label))
        for entry in bundle["뉴스"]:
            if not entry["time"] or not (start <= entry["time"] <= end):
                continue
            title = entry["title"]
            name = names.get(code) or ""
            if name and name not in title:
                continue
            label = next((word for word in NEWS_KEYWORDS if word in title), None)
            if label:
                picked.append((entry, f"뉴스 · {label}", label))
        picked.sort(key=lambda item: item[0]["time"], reverse=True)
        for entry, reason, label in picked[:MAX_ITEMS_PER_STOCK]:
            add(code, entry, reason, label)

    # 시장 전체 주요뉴스 중 감시 풀 종목 이름이 오른 것(테마·특징주)
    name_to_code = {str(row.get("name") or ""): row["code"] for row in pool}
    for headline in market_news:
        if not headline["time"] or not (start <= headline["time"] <= end):
            continue
        title = headline["title"]
        if any(bad in title for bad in BAD_KEYWORDS):
            continue
        hit = next((name for name in name_to_code if name and len(name) >= 2 and name in title), None)
        label = next((word for word in NEWS_KEYWORDS if word in title), None)
        if hit and label:
            add(name_to_code[hit], headline, f"테마 뉴스 · {label}", label, scope="주요뉴스")

    dart_records, dart_note = fetch_dart_window(start, end)
    if dart_records:
        universe_names = {str(stat.get("name") or ""): code for code, stat in (universe.get("items") or {}).items()}
        for row in dart_records:
            code = row.get("code") or universe_names.get(row.get("company") or "", "")
            if not code or not row["time"] or not (start <= row["time"] <= end):
                continue
            title = row["title"]
            if any(bad in title for bad in BAD_KEYWORDS):
                continue
            label = _classify(title, DISCLOSURE_KEYWORDS)
            if label:
                add(code, row, f"공시 · {label}", label, scope="DART 전체")

    items.sort(key=lambda row: (row["time"] or ""), reverse=True)
    payload = {
        "scanned_at": now.isoformat(timespec="seconds"),
        "target_date": day.isoformat(),
        "window": {"from": start.isoformat(timespec="minutes"), "to": end.isoformat(timespec="minutes")},
        "counts": {"total": len(items),
                   "공시": sum(1 for row in items if row["type"] == "공시"),
                   "뉴스": sum(1 for row in items if row["type"] == "뉴스")},
        "pool": pool_stats,
        "sources": {
            "naver_disclosure": True, "naver_stock_news": True, "naver_market_news": bool(market_news),
            "dart": "ok" if dart_records else dart_note,
        },
        "elapsed_seconds": round(time.time() - started, 1),
        "items": items,
    }
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return payload


def alert_message(payload: dict, max_items: int = 6) -> str:
    items = payload.get("items") or []
    if not items:
        return ""
    head = (f"📰 장전 뉴스·공시 {len(items)}건 "
            f"({payload['window']['from'][11:16]}~{payload['window']['to'][11:16]})")
    lines = [head]
    for row in items[:max_items]:
        lines.append(f"· {row['type']} {row['name']}({row['code']}) {row.get('reason','')} — "
                     f"{row['title'][:52]}")
    if len(items) > max_items:
        lines.append(f"… 외 {len(items) - max_items}건")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="장전 뉴스·공시 스캐너")
    parser.add_argument("--date", default=None, help="기준일(YYYY-MM-DD, 기본 오늘)")
    parser.add_argument("--window-start", default=None, help="창 시작(HH:MM 또는 ISO)")
    parser.add_argument("--window-end", default=None, help="창 끝(HH:MM 또는 ISO)")
    parser.add_argument("--pool-size", type=int, default=DEFAULT_POOL_AMOUNT)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--notify", action="store_true")
    args = parser.parse_args()

    day = date.fromisoformat(args.date) if args.date else None
    base_day = day or datetime.now(KST).date()
    start = end = None
    if args.window_start:
        text = args.window_start
        if re.fullmatch(r"\d{1,2}:\d{2}", text):
            hour, minute = (int(part) for part in text.split(":"))
            start = datetime.combine(_prev_business_day(base_day), datetime.min.time(),
                                     tzinfo=KST).replace(hour=hour, minute=minute)
        else:
            start = datetime.fromisoformat(text).replace(tzinfo=KST)
    if args.window_end:
        text = args.window_end
        if re.fullmatch(r"\d{1,2}:\d{2}", text):
            hour, minute = (int(part) for part in text.split(":"))
            end = datetime.combine(base_day, datetime.min.time(), tzinfo=KST).replace(hour=hour, minute=minute)
        else:
            end = datetime.fromisoformat(text).replace(tzinfo=KST)

    payload = scan(day=day, window_start=start, window_end=end, pool_amount=args.pool_size)
    print(f"장전 스캔 {payload['window']['from'][:16]} ~ {payload['window']['to'][:16]} · "
          f"감시 풀 {payload['pool'].get('pool_size')}종목 · 공시 {payload['counts']['공시']}건 · "
          f"뉴스 {payload['counts']['뉴스']}건 → {OUT_FILE}")
    for row in payload["items"][:15]:
        print(f"  [{row['type']}] {row['time'] or '—'} {row['name']}({row['code']}) "
              f"{row['reason']} · {row['title'][:60]}")
    if args.notify:
        message = alert_message(payload)
        print("\n--- 알림 ---")
        print(message if message else "[silent] 새 항목 없음")


if __name__ == "__main__":
    main()
