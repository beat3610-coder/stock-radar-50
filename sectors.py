"""국내(코스피·코스닥) 종목 업종명: 네이버 증권 업종분류 + 커밋 스냅샷 폴백.

왜 필요한가
- 종목 구성의 1순위는 `naver_api_universe.naver_api_top100`(네이버 시총순위 API)인데,
  이 응답에는 업종이 없어 모든 종목이 `업종 확인 불가`로 채워졌다. 그래서 라이브 화면에
  `업종 조회 실패 100개` 경고가 상시 떴다.
- Render처럼 KRX·KIND(kind.krx.co.kr) 직접 조회가 막히는 환경에서도 업종을 채우려면,
  네이버 증권이 실제로 표시하는 업종분류를 읽어 오면 된다. 추측으로 업종을 만들지 않는다.

어떻게 채우나
1. `data/kr_sectors.json` 스냅샷(네이버 증권에서 실제로 읽어 저장한 업종명·기준일)을 먼저 쓴다.
   → 네트워크가 없거나 느려도 화면이 즉시 뜬다.
2. 스냅샷에 없는 종목만 네이버 증권에서 실시간으로 읽는다.
   - 종목별 `industryCode`: `https://m.stock.naver.com/api/stock/{code}/integration`
   - 업종 번호 → 업종명: `https://m.stock.naver.com/api/stocks/industry/{no}` 의 `groupInfo.name`
3. 두 경로에서도 못 찾은 종목만 `업종 확인 불가`로 남긴다(0으로 채우거나 지어내지 않음).

갱신
  python sectors.py --refresh     # 지금 시총 상위 100+100 종목의 업종을 네이버에서 읽어 스냅샷 저장
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

UNKNOWN = "업종 확인 불가"
SNAPSHOT_PATH = Path(__file__).resolve().parent / "data" / "kr_sectors.json"
NAVER_STOCK_URL = "https://m.stock.naver.com/api/stock/{code}/integration"
NAVER_GROUP_URL = "https://m.stock.naver.com/api/stocks/industry/{no}"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://m.stock.naver.com/",
}


def _norm(code):
    return str(code).strip().split(".")[0].zfill(6)


def _clean(value):
    text = str(value).strip() if value is not None else ""
    return "" if text.lower() in ("", "nan", "none", "-", "0") else text


def _blank(value):
    """업종이 비었거나 '업종 확인 불가'면 채워야 할 대상으로 본다."""
    text = _clean(value)
    return not text or text == UNKNOWN


def load_snapshot(path=SNAPSHOT_PATH):
    """커밋된 업종 스냅샷 → {"captured": str|None, "sectors": {code: 업종명}}."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {"captured": None, "sectors": {}}
    sectors = {}
    for code, value in (data.get("sectors") or {}).items():
        value = _clean(value)
        if value:
            sectors[_norm(code)] = value
    return {"captured": data.get("captured"), "sectors": sectors}


def _session():
    import requests
    session = requests.Session()
    session.headers.update(HEADERS)
    return session


def naver_industry(codes, fetcher=None, workers=8, timeout=8):
    """네이버 증권에서 종목별 업종명을 읽는다.

    `fetcher(code)`가 (industry_code, industry_name)을 돌려주도록 바꿔 끼울 수 있다.
    실패한 종목은 결과에서 빼고 사유를 남긴다(추측 금지).
    """
    codes = [_norm(code) for code in codes if _clean(code)]
    result, problems = {}, []
    if not codes:
        return result, problems
    if fetcher is None:
        session = _session()
        group_names = {}

        def group_name(no):
            if no in group_names:
                return group_names[no]
            try:
                payload = session.get(NAVER_GROUP_URL.format(no=no), timeout=timeout).json()
                name = _clean((payload.get("groupInfo") or {}).get("name"))
            except Exception:
                name = ""
            group_names[no] = name
            return name

        def fetch(code):
            payload = session.get(NAVER_STOCK_URL.format(code=code), timeout=timeout).json()
            return _clean(payload.get("industryCode")), group_name

        def one(code):
            industry_code, name_of = fetch(code)
            return name_of(industry_code) if industry_code else ""

        fetcher = one

    def safe(code):
        try:
            value = fetcher(code)
        except Exception as exc:  # noqa: BLE001 - 원천 실패는 결측으로 남긴다
            return code, {"error": str(exc)[:120]}
        return code, _clean(value) if isinstance(value, str) else ""

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        for code, value in pool.map(safe, codes):
            if isinstance(value, dict):
                problems.append({"ticker": code, **value})
            elif value:
                result[code] = value
    return result, problems


def enrich_rows(rows, snapshot=None, live=True, fetcher=None, workers=8, timeout=8):
    """(code, name, sector) 행 목록의 빈 업종을 스냅샷 → 네이버 실시간 순으로 채운다.

    이미 값이 있는 업종은 건드리지 않는다. 반환값은 (새 행 목록, 화면에 붙일 한 줄 설명).
    """
    snap = snapshot if snapshot is not None else load_snapshot()
    known = snap.get("sectors") or {}
    filled, from_snapshot, from_live, problems = {}, 0, 0, []
    missing = []
    for code, _name, sector in rows:
        code = _norm(code)
        if not _blank(sector):
            continue
        if known.get(code):
            filled[code] = known[code]
            from_snapshot += 1
        else:
            missing.append(code)
    if live and missing:
        found, problems = naver_industry(missing, fetcher=fetcher, workers=workers, timeout=timeout)
        filled.update(found)
        from_live = len(found)
    out = [(code, name, _clean(sector) if not _blank(sector) else (filled.get(_norm(code)) or UNKNOWN))
           for code, name, sector in rows]
    covered = sum(1 for _code, _name, sector in out if not _blank(sector))
    if not rows:
        return out, ""
    if covered == len(out):
        note = f" / 업종 네이버 증권 {covered}/{len(out)} 확인"
        if from_live:
            note += f" (실시간 {from_live})"
        elif snap.get("captured"):
            note += f" (스냅샷 {snap.get('captured')})"
        if problems:
            note += f" / 일부 실시간 조회 실패 {len(problems)}건은 스냅샷 사용"
        return out, note
    return out, (f" / 업종 {covered}/{len(out)} 확인 "
                 f"(스냅샷 {from_snapshot}·실시간 {from_live}, 나머지는 {UNKNOWN})")


def build_snapshot(rows_by_market, captured=None):
    """(code, name, sector) 행들 → 스냅샷 dict. 실제 조회값만 저장한다."""
    names, sectors, markets = {}, {}, {}
    for market, rows in rows_by_market.items():
        markets[market] = 0
        for code, name, sector in rows:
            code = _norm(code)
            value = _clean(sector)
            if not value or value == UNKNOWN:
                continue
            names[code] = str(name).strip()
            sectors[code] = value
            markets[market] += 1
    return {"kind": "kr-sectors",
            "source": "Naver 증권 업종분류 (m.stock.naver.com integration industryCode + /api/stocks/industry/{no} groupInfo.name)",
            "captured": captured or date.today().isoformat(),
            "markets": markets,
            "sectors": dict(sorted(sectors.items())),
            "names": dict(sorted(names.items()))}


def refresh(path=SNAPSHOT_PATH):
    """지금 시총 상위 100+100 종목의 업종을 네이버에서 읽어 스냅샷을 다시 쓴다."""
    from naver_api_universe import naver_api_top100
    rows_by_market = {}
    for market in ("KR", "KQ"):
        rows, _source = naver_api_top100(market)
        enriched, note = enrich_rows(rows, snapshot={"sectors": {}}, live=True)
        rows_by_market[market] = enriched
        print(f"{market} {note}")
    snapshot = build_snapshot(rows_by_market)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(snapshot, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"WROTE {path} sectors={len(snapshot['sectors'])} markets={snapshot['markets']}")
    return snapshot


def main(argv=None):
    parser = argparse.ArgumentParser(description="국내 업종명 스냅샷 관리")
    parser.add_argument("--refresh", action="store_true", help="네이버 증권에서 다시 읽어 스냅샷 저장")
    parser.add_argument("--path", default=str(SNAPSHOT_PATH))
    args = parser.parse_args(argv)
    if args.refresh:
        refresh(args.path)
        return 0
    snapshot = load_snapshot(args.path)
    print(json.dumps({"captured": snapshot["captured"], "sectors": len(snapshot["sectors"]),
                      "path": str(SNAPSHOT_PATH)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
