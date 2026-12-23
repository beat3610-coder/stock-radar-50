"""🔥 테마·급등 레이더 웹 탭 — 장전 뉴스·공시(08:45) + 장중 수급·돌파(09:25).

기존 200종목 `🟢 매수`(B+D+E + S+) 모델과 **별도 탭·별도 파일·별도 용어**다.
이 화면은 JSON만 읽고, 스캔은 `theme_radar.py --scan` · `premarket_news.py`가 만든다.

  data/premarket-news-latest.json   장전 뉴스·공시(08:45)
  data/theme-radar-latest.json      장중 A/C/B 후보(09:25, 필요하면 '지금 스캔' 버튼)

로컬 JSON이 오래됐으면 저장소 `main`의 같은 파일(raw)을 짧게 확인해 더 새로운 쪽을 쓴다.
그래야 스캔 JSON을 push만 해도 Render 재배포 없이 화면이 최신이 된다.
"""
from __future__ import annotations

import html
import json
import math
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

KST = timezone(timedelta(hours=9))

DATA_DIR = Path(__file__).resolve().parent / "data"
RAW_BASE = "https://raw.githubusercontent.com/beat3610-coder/stock-radar-50/main/data/"
REMOTE_TTL_SECONDS = 90
_REMOTE_MEMO: dict[str, tuple[float, dict | None]] = {}

SESSION_LABELS = {"장중": "🟢 장중", "장전": "⏰ 장전", "휴장(주말)": "🌙 주말"}

# ── 교차 신호(기존 🟢 매수·🟡 관심 ↔ 🔥 급등 A안/B안) ─────────────────────────
# 급등 레이더(A/B)와 매수 탭의 기존 매수 판정이 같은 종목에 걸리면 둘 다 놓치지 않게
# 두 화면(매수 탭 표·레이더 표)에 '🟢 매수 + 🔥 급등 A안' 같은 교차 라벨을 함께 붙인다.
# 표시 전용이며 기존 매수 판정·필터·데이터는 바꾸지 않는다.
BAND_LABELS = {"A": "A안", "B": "B안"}
OVERLAP_COLUMN = "교차 신호"
NO_OVERLAP = "—"


# ── 데이터 로딩 ─────────────────────────────────────────────────────────────
def _read_local(name: str) -> dict | None:
    path = DATA_DIR / name
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _read_remote(name: str) -> dict | None:
    cached = _REMOTE_MEMO.get(name)
    if cached and time.time() - cached[0] < REMOTE_TTL_SECONDS:
        return cached[1]
    payload = None
    try:
        import urllib.request
        request = urllib.request.Request(RAW_BASE + name, headers={"User-Agent": "stock-radar-theme-tab"})
        with urllib.request.urlopen(request, timeout=3.5) as response:
            payload = json.loads(response.read().decode("utf-8", "replace"))
    except Exception:
        payload = None
    _REMOTE_MEMO[name] = (time.time(), payload)
    return payload


def load_payload(name: str, timestamp_key: str = "scanned_at") -> tuple[dict | None, str]:
    """로컬 파일과 저장소 main의 최신본을 비교해 더 새로운 쪽을 쓴다."""
    local = _read_local(name)
    remote = _read_remote(name)
    if remote and (not local or str(remote.get(timestamp_key) or "") > str(local.get(timestamp_key) or "")):
        return remote, "저장소 최신본"
    return local, "서버 파일"


# ── 교차 신호 계산 ──────────────────────────────────────────────────────────
def _code(value) -> str:
    """종목 코드를 비교 가능한 문자열로(국내 6자리 숫자는 앞자리 0을 채운다)."""
    text = str(value or "").strip()
    if text.endswith(".0"):
        text = text[:-2]
    if text.isdigit() and len(text) < 6:
        return text.zfill(6)
    return text


def radar_bands(live: dict | None) -> dict[str, list[str]]:
    """장중 급등 후보 A/B → {종목코드: ['A안', 'B안']} (같은 종목이 양쪽에 걸리면 둘 다)."""
    bands: dict[str, list[str]] = {}
    for band in ("A", "B"):
        for row in (live or {}).get(band) or []:
            code = _code((row or {}).get("code"))
            label = BAND_LABELS.get(band)
            if code and label:
                bucket = bands.setdefault(code, [])
                if label not in bucket:
                    bucket.append(label)
    return bands


def flash_text(bands) -> str:
    return "·".join(str(b) for b in (bands or []) if b)


def combined_label(stage=None, bands=None, pre: bool = False) -> str:
    """기존 매수 판정과 급등 레이더를 합친 라벨. 예: '🟢 매수 + 🔥 급등 A안'."""
    parts = []
    if stage:
        parts.append(str(stage))
    if bands:
        parts.append("🔥 급등 " + flash_text(bands))
    if pre:
        parts.append("📰 장전 재료")
    return " + ".join(parts) if parts else NO_OVERLAP


def buy_stage_lookup_from_rows(rows, elite_snapshot, market: str = "KR"):
    """매수 탭에서 분석한 행 목록 → ({코드: '🟢 매수'|'🟡 관심'}, 분석한 전체 코드 set).

    표 화면과 같은 경로(signal_badge.badge_frame → elite_badge.judge)를 거쳐 판정하므로
    표의 배지와 어긋나지 않는다. ⚪ 관망·🔴 매도 종목은 값에는 넣지 않되 set에는 남겨,
    저장된 라이브 파일의 옛 판정이 화면 표와 다르게 섞이지 않게 한다.
    """
    import elite_badge
    import signal_badge

    rows = list(rows or [])
    if not rows:
        return {}, set()
    frame = pd.DataFrame(rows)
    if "코드" not in frame.columns or signal_badge.BADGE_COLUMN not in frame.columns:
        return {}, set()
    view = signal_badge.badge_frame(frame)
    view = elite_badge.judge(view, elite_snapshot, market)
    stages, seen = {}, set()
    for code, value in zip(view["코드"], view[signal_badge.BADGE_COLUMN]):
        key = _code(code)
        if not key:
            continue
        seen.add(key)
        stage = signal_badge.stage_of(value)
        if stage in (signal_badge.BUY, signal_badge.WATCH):
            stages[key] = stage
    return stages, seen


def buy_stage_lookup_from_live(live: dict | None, elite_snapshot: dict | None = None,
                               market: str | None = None) -> dict[str, str]:
    """저장된 라이브 후보 파일의 오늘 신호에서 {코드: '🟢 매수'|'🟡 관심'}을 뽑는다.

    라이브 파일 기준일이 오래됐으면(🟢 매수 잠금과 같은 규칙) 아무것도 주장하지 않는다.
    RISK_OFF 코호트는 신규 진입이 차단되므로 비운다.
    market('KR'·'KQ'·'US')을 주면 그 시장의 코호트(매수 탭의 현재 시장과 같은 범위)만 본다.
    """
    import elite_badge

    if not isinstance(live, dict) or not live.get("cohorts"):
        return {}
    snap = elite_snapshot or elite_badge.snapshot(live)
    if (snap or {}).get("status") != "ok" or not snap.get("fresh"):
        return {}
    allowed = set(elite_badge.MARKET_COHORTS.get(market, ())) if market is not None else None
    lookup: dict[str, str] = {}
    for cohort, block in (live.get("cohorts") or {}).items():
        if allowed is not None and cohort not in allowed:
            continue
        block = block or {}
        if str((block.get("diagnostics") or {}).get("market_regime")) == "RISK_OFF":
            continue
        for row in block.get("today_signals") or []:
            row = row or {}
            code = _code(row.get("ticker") or row.get("code"))
            if not code:
                continue
            decision = (row.get("stages") or {}).get(elite_badge.ELITE_STAGE) or {}
            elite = row.get("elite")
            is_buy = (decision.get("accepted") is True and isinstance(elite, dict)
                      and elite.get("s_plus") is True)
            # 같은 종목에 🟢 매수와 🟡 관심 행이 섞여 있으면 🟢 매수를 남긴다.
            if is_buy or code not in lookup:
                lookup[code] = "🟢 매수" if is_buy else "🟡 관심"
    return lookup


def buy_badge_lookup(session_rows=None, elite_snapshot=None, market: str = "KR",
                     live: dict | None = None) -> dict[str, str]:
    """매수 탭 판정 사본 — 세션 분석 행(화면 표와 동일) 우선 + 저장 라이브 파일 보완."""
    lookup = buy_stage_lookup_from_live(live, elite_snapshot, market) if live else {}
    stages, seen = buy_stage_lookup_from_rows(session_rows, elite_snapshot, market)
    for code in seen:          # 세션에서 판정한 종목은 표에서 본 배지가 기준이다(관망·매도 포함).
        lookup.pop(code, None)
    lookup.update(stages)
    return lookup


def overlap_rows(buy_badges: dict | None, live: dict | None) -> list[dict]:
    """급등 A/B 후보와 기존 매수 판정(🟢 매수·🟡 관심) 양쪽에 걸린 종목 목록."""
    if not buy_badges:
        return []
    names = {}
    for band in ("A", "B"):
        for row in (live or {}).get(band) or []:
            code = _code((row or {}).get("code"))
            if code:
                names.setdefault(code, (row or {}).get("name") or "")
    out = []
    for code, band_list in radar_bands(live).items():
        stage = buy_badges.get(code)
        if not stage:
            continue
        out.append({"종목": names.get(code, ""), "코드": code, "매수 판정": stage,
                    "급등 레이더": flash_text(band_list),
                    OVERLAP_COLUMN: combined_label(stage, band_list)})
    return out


def buy_table_overlap_labels(frame, radar_map: dict | None) -> list[str]:
    """매수 탭 표(행=종목)에 붙일 교차 라벨 목록. 겹친 행만 '🟢 매수 + 🔥 급등 A안', 나머지는 '—'."""
    if frame is None or len(frame) == 0 or "코드" not in getattr(frame, "columns", []):
        return []
    stages = list(frame["매매 판단"]) if "매매 판단" in frame.columns else [""] * len(frame)
    labels = []
    for code, stage in zip(frame["코드"], stages):
        band_list = (radar_map or {}).get(_code(code))
        labels.append(combined_label(str(stage), band_list) if band_list else NO_OVERLAP)
    return labels


def current_live_payload(st=None) -> dict:
    """화면과 같은 기준의 장중 급등 자료(세션의 '지금 스캔' 결과가 있으면 그것)."""
    if st is not None and st.session_state.get("theme_radar_live"):
        return st.session_state["theme_radar_live"]
    live, _ = load_payload("theme-radar-latest.json")
    return live or {}


# ── 표 만들기 ───────────────────────────────────────────────────────────────
def _intraday_frame(rows: list[dict], show_rank: bool = False,
                    buy_badges: dict | None = None, bands: dict | None = None) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    out = pd.DataFrame({
        "종목": [f"{r.get('name','')}" for r in rows],
        "코드": [r.get("code", "") for r in rows],
        "등락률": [r.get("change_pct") for r in rows],
        "현재가": [r.get("price") for r in rows],
        "거래대금(억)": [r.get("amount_eok") for r in rows],
        "거래량 배수": [r.get("vol_mult") for r in rows],
        "손절(−5%)": [r.get("stop_price") for r in rows],
        "포착 사유": [r.get("reason", "") for r in rows],
    })
    if "c_band" in frame.columns:
        out.insert(6, "C안(3~5일)", ["✅" if flag else "—" for flag in frame["c_band"]])
    if show_rank and "amt_rank" in frame.columns:
        out.insert(5, "거래대금 순위", [int(r) if r else None for r in frame["amt_rank"]])
    if buy_badges is not None:
        # 교차 신호: 급등 A/B 후보가 기존 매수 판정(🟢 매수·🟡 관심)에도 걸렸는지 합쳐 보여 준다.
        labels = []
        for row in rows:
            code = _code(row.get("code"))
            stage = buy_badges.get(code)
            band_list = (bands or {}).get(code) or []
            labels.append(combined_label(stage, band_list) if stage else NO_OVERLAP)
        out.insert(2, OVERLAP_COLUMN, labels)
    return out


def _premarket_frame(items: list[dict], buy_badges: dict | None = None) -> pd.DataFrame:
    if not items:
        return pd.DataFrame()
    rows = []
    for item in items:
        stamp = str(item.get("time") or "")
        rows.append({
            "종목": item.get("name") or "",
            "구분": item.get("type") or "",
            "시각": stamp[5:16].replace("T", " ") if stamp else "—",
            "사유": (item.get("reason") or "").replace("공시 · ", "").replace("뉴스 · ", ""),
            "제목": html.unescape(item.get("title") or ""),
            "출처": item.get("url") or "",
        })
    frame = pd.DataFrame(rows)
    if buy_badges is not None:
        labels = []
        for item in items:
            stage = buy_badges.get(_code(item.get("code")))
            labels.append(combined_label(stage, pre=True) if stage else NO_OVERLAP)
        frame.insert(1, OVERLAP_COLUMN, labels)
    return frame


def _metric_line(st, label: str, value: str) -> None:
    st.markdown(f"**{label}** · {value}")


def _radar_card_html(label: str, rows: list[dict], available: bool) -> str:
    """Compact phone-friendly card; names and move percentages come from the same scan as the table."""
    if not available:
        count,items="미확인",'<div style="font-size:.9rem;opacity:.76">급등 종목 자료를 확인하지 못했습니다.</div>'
    else:
        count=f"{len(rows)}건"
        names=[]
        for r in rows:
            name=html.escape(str(r.get("name") or r.get("code") or "종목명 미확인"))
            try:
                move=float(r.get("change_pct"))
                pct=f"{move:+.2f}%" if math.isfinite(move) else "등락률 미확인"
            except (TypeError,ValueError):
                pct="등락률 미확인"
            names.append(f'<div style="display:flex;justify-content:space-between;align-items:baseline;gap:8px;padding:6px 0;border-top:1px solid #64748b30"><span style="font-weight:650;min-width:0;overflow-wrap:anywhere">{name}</span><span style="font-weight:700;font-variant-numeric:tabular-nums;white-space:nowrap">{html.escape(pct)}</span></div>')
        items="".join(names) or '<div style="font-size:.9rem;opacity:.76">조건에 맞는 종목 없음</div>'
    return (f'<div style="padding:14px;border:1px solid #64748b38;border-radius:15px;min-width:0">'
            f'<div style="font-size:14px;font-weight:650">{html.escape(label)}</div>'
            f'<div style="font-size:clamp(1.35rem,3vw,1.8rem);font-weight:800;line-height:1.35;margin:4px 0 8px">{count}</div>'
            f'{items}</div>')

def _recompute(st):
    """'지금 스캔' 결과를 세션에서 꺼내 표에 쓸 값으로 만든다."""
    fresh = st.session_state.get("theme_radar_live")
    if not fresh:
        return None
    return fresh


# ── render ──────────────────────────────────────────────────────────────────
def _unified_watch_rows(live: dict | None) -> tuple[list[dict], bool]:
    """One card per code. Do not silently interpret unavailable input as zero matches."""
    if not isinstance(live, dict):
        return [], False
    complete = bool(live.get("scanned_at")) and live.get("session") == "장중" and not live.get("notes")
    watched = live.get("watched")
    complete = bool(complete and isinstance(watched, (int, float)) and watched > 0)
    merged: dict[str, dict] = {}
    for band in ("A", "B"):
        rows = live.get(band)
        if not isinstance(rows, list):
            complete = False
            continue
        for row in rows:
            if not isinstance(row, dict) or not _code(row.get("code")):
                complete = False
                continue
            code = _code(row["code"])
            if code not in merged:
                merged[code] = {**row, "code": code, "_bands": [], "_reasons": []}
            item = merged[code]
            if band not in item["_bands"]:
                item["_bands"].append(band)
            # Conflicting price fields from the same snapshot must not be guessed.
            for field in ("price", "change_pct"):
                if item.get(field) != row.get(field):
                    item[field] = None
                    complete = False
            for reason in str(row.get("reason") or "").split(" · "):
                if reason and reason not in item["_reasons"]:
                    item["_reasons"].append(reason)
    return list(merged.values()), complete


def _display_number(value, fmt: str, fallback: str = "미확인") -> str:
    try:
        n = float(value)
        return format(n, fmt) if math.isfinite(n) else fallback
    except (TypeError, ValueError):
        return fallback


def _watch_card_html(row: dict, buy_badges: dict | None) -> str:
    code = str(row["code"])
    label = "초기·강한 급등 모두" if len(row["_bands"]) == 2 else (
        "급등 초기" if "A" in row["_bands"] else "강한 급등")
    name = html.escape(str(row.get("name") or code))
    pct = _display_number(row.get("change_pct"), "+.2f")
    pct = pct + "%" if pct != "미확인" else pct
    price = _display_number(row.get("price"), ",.0f")
    price = price + "원" if price != "미확인" else price
    reason = []
    if row.get("high_break"):
        reason.append("최근 20일 최고가 돌파")
    if "B" in row["_bands"] and row.get("first_surge"):
        reason.append("최근 5일 중 첫 급등")
    if row.get("amount_eok") is not None:
        amt = _display_number(row["amount_eok"], ",.0f")
        if amt != "미확인":
            reason.append(f"거래대금 {amt}억 원")
    if row.get("vol_mult") is not None and "A" in row["_bands"]:
        mult = _display_number(row["vol_mult"], ".1f")
        if mult != "미확인":
            reason.append(f"하루 환산 거래량 평균의 {mult}배")
    why = " · ".join(reason) or " · ".join(row["_reasons"]) or "감지 이유 미확인"
    stage = (buy_badges or {}).get(code)
    stage_html = (f'<div style="margin-top:5px;font-size:.84rem;font-weight:650">기존 목록에도 있음: {html.escape(str(stage))}</div>'
                  if stage else "")
    return (
        '<div style="border:1px solid #64748b40;border-radius:14px;padding:13px 15px;margin:8px 0;min-width:0">'
        '<div style="display:flex;flex-wrap:wrap;justify-content:space-between;gap:6px 12px;align-items:baseline">'
        f'<strong style="font-size:1.08rem;overflow-wrap:anywhere">{name}</strong>'
        f'<strong style="font-size:1.12rem;font-variant-numeric:tabular-nums">{html.escape(pct)}</strong></div>'
        '<div style="display:flex;flex-wrap:wrap;gap:5px 10px;align-items:center;font-size:.88rem;margin:5px 0">'
        f'<span style="border:1px solid #64748b60;border-radius:6px;padding:2px 7px;font-weight:650">{html.escape(label)}</span>'
        f'<span>포착가 {html.escape(price)}</span></div>'
        f'<div style="font-size:.87rem;line-height:1.55;overflow-wrap:anywhere">{html.escape(why)}</div>'
        f'{stage_html}</div>'
    )


def render(st, key_prefix: str = "", buy_badges: dict | None = None) -> None:
    """Mobile-first watch list. Display only; the underlying A/B and trade rules are unchanged."""
    def _key(name: str) -> str:
        return f"{key_prefix}{name}"

    pre, pre_source = load_payload("premarket-news-latest.json")
    live, live_source = load_payload("theme-radar-latest.json")
    if st.session_state.get("theme_radar_live"):
        saved = st.session_state["theme_radar_live"]
        if str(saved.get("scanned_at") or "") > str((live or {}).get("scanned_at") or ""):
            live, live_source = saved, "방금 확인"

    st.subheader("⚡ 급등 관찰 종목")
    now = datetime.now(KST)
    scanned = str((live or {}).get("scanned_at") or "")
    scan_time = scanned[:16].replace("T", " ") if scanned else "미확인"
    is_today = scanned[:10] == now.date().isoformat() if scanned else False
    rows, complete = _unified_watch_rows(live)
    historical = " · 이전 날짜" if scanned and not is_today else ""
    if complete:
        st.markdown(f"**{len(rows)}종목 포착** · {scan_time}{historical}")
    else:
        st.markdown(f"**{'일부 자료' if rows else '급등 자료'} 미확인** · {scan_time}{historical}")
    st.caption("등락률과 가격은 당시 포착값이며 현재 가격이 아닙니다.")
    st.info("매수 추천이 아닙니다. 다음 거래일 가격과 거래량 변화를 관찰하세요. 10억 가상투자의 매수·관심 신호와는 별개입니다.")
    if rows:
        for row in rows:
            st.markdown(_watch_card_html(row, buy_badges), unsafe_allow_html=True)
    elif complete:
        st.caption("해당 스캔에서는 급등 조건을 충족한 종목이 없습니다.")
    else:
        st.caption("자료 미확인은 0종목이라는 뜻이 아닙니다. 다음 자동 확인 결과를 기다려 주세요.")

    pre_items = (pre or {}).get("items") or []
    news_count = f"{len(pre_items)}건" if isinstance((pre or {}).get("items"), list) else "미확인"
    with st.expander(f"📰 장 시작 전 주목할 뉴스 · {news_count}", expanded=False):
        window = (pre or {}).get("window") or {}
        pool = (pre or {}).get("pool") or {}
        if window:
            st.caption(f"수집 구간 {str(window.get('from',''))[:16].replace('T',' ')}부터 "
                       f"{str(window.get('to',''))[:16].replace('T',' ')}까지 · 확인 대상 "
                       f"{pool.get('pool_size','미확인')}종목 · 출처: 네이버 증권 공시·뉴스 · {pre_source}")
        if pre_items:
            st.dataframe(
                _premarket_frame(pre_items, buy_badges=buy_badges), hide_index=True, use_container_width=True,
                key=_key("theme_radar_premarket"),
                column_config={
                    "출처": st.column_config.LinkColumn("출처", display_text="열기", width="small"),
                    "제목": st.column_config.TextColumn("제목", width="large"),
                },
            )
        else:
            st.caption("자료가 없거나 확인 대상에서 발견되지 않았습니다.")
        sources = (pre or {}).get("sources") or {}
        if sources.get("dart") and sources.get("dart") != "ok":
            st.caption("전체 공시 조회가 연결되지 않아 확인 대상 종목의 뉴스·공시만 표시합니다.")

    with st.expander("선정 기준·연구 결과·갱신 내역", expanded=False):
        st.markdown(
            "- **급등 초기(A안):** 주가 4%에서 18% 상승, 하루 환산 거래량이 최근 20일 평균의 5배 이상, 최근 20일 최고가 돌파, 거래대금 100억 원 이상.\n"
            "- **강한 급등(B안):** 주가 7%에서 22% 상승, 거래대금 상위 50위, 최근 5일 중 첫 급등.\n"
            "- **초기·강한 급등 모두:** 동일 종목이 A안과 B안에 함께 포착되었다는 뜻이며 더 높은 승률을 보장하지 않습니다.\n"
            "- **연구(C안):** 급등 초기 중 상승률 4%에서 10% 구간을 3거래일부터 5거래일까지 관찰. 과거 140건의 5거래일 평균 +2.0%, 한 구간 연구값이며 미래 수익과 다릅니다.\n"
            "- 과거 연구에서 A안 추격 및 B안 5거래일 수익은 마이너스였습니다. B안 연구 승률 50%에서 56%입니다. 손절 5%는 연구 참고 기준이지 주문이나 추천이 아닙니다.\n"
            "- 하루 환산 거래량은 포착 때의 거래량을 하루 기준으로 환산하여 최근 20일 평균과 비교한 값이며 종일 확정 거래량과 다릅니다.\n"
            "- 등락률은 포착가와 직전 거래일 종가로 계산합니다. 오전 9시 25분 자동 확인을 기본으로 합니다."
        )
        st.caption(f"포착 당시 구분: {(live or {}).get('session') or '미확인'} · "
                   f"확인 대상 {(live or {}).get('universe_count','미확인')}종목 · "
                   f"검토 후보 {(live or {}).get('pool','미확인')}종목 · "
                   f"종목 목록 기준일 {(live or {}).get('universe_hist_through','미확인')} · {live_source}")
        # No out-of-session scan that would overwrite a useful morning watch list.
        can_scan = now.weekday() < 5 and (9 * 60 <= now.hour * 60 + now.minute < 15 * 60 + 30)
        if st.button("장중 다시 확인", use_container_width=True, key=_key("theme_radar_scan_now"),
                     disabled=not can_scan, help="평일 장중에만 확인할 수 있습니다. 오전 9시 25분 자동 확인이 기본입니다."):
            try:
                with st.spinner("장중 시세 확인 중…"):
                    import theme_radar
                    candidate = theme_radar.scan_now(write=False)
                    _, verified = _unified_watch_rows(candidate)
                    if not verified:
                        raise ValueError("시세 미확인")
                    st.session_state["theme_radar_live"] = candidate
                st.rerun()
            except Exception as exc:
                st.error(f"다시 확인하지 못했습니다({type(exc).__name__}). 기존 포착 목록을 유지합니다.")
