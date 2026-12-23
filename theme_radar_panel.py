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
def render(st, key_prefix: str = "", buy_badges: dict | None = None) -> None:
    """🔥 테마·급등 레이더 화면.

    key_prefix: 같은 화면을 매수 탭과 🔥 테마 탭에 함께 그릴 때 Streamlit 위젯 key가
        겹치지 않도록 붙이는 접두사(버튼·표 key에만 붙인다).
    buy_badges: {종목코드: '🟢 매수'|'🟡 관심'} — 매수 탭의 기존 매수 판정 사본.
        주어지면 급등 A/B·장전 재료와 겹치는 종목에 '🟢 매수 + 🔥 급등 A안' 같은
        교차 라벨을 함께 표시한다(표시 전용).
    """
    def _key(name: str) -> str:
        return f"{key_prefix}{name}"

    st.subheader("🔥 테마·급등 레이더")
    st.caption("장 시작 전 뉴스와 오전 9시 25분 급등 종목을 보여줍니다. 일반 매수 신호와는 별개이며 수익을 보장하지 않습니다." + (" 교차 신호는 매수·관심 목록에도 잡힌 종목입니다." if buy_badges is not None else ""))

    pre, pre_source = load_payload("premarket-news-latest.json")
    live, live_source = load_payload("theme-radar-latest.json")

    pre_items = (pre or {}).get("items") or []
    if st.session_state.get("theme_radar_live"):
        live = st.session_state["theme_radar_live"]
        live_source = "방금 스캔"
    a_rows = (live or {}).get("A") or []
    b_rows = (live or {}).get("B") or []
    bands_map = radar_bands(live)

    scanned = str((live or {}).get("scanned_at") or "")
    scan_day=datetime.now(KST).date().isoformat()
    scan_time=scanned[:16].replace("T"," ") if scanned else "미확인"
    previous=" · 이전 날짜 자료" if scanned and scanned[:10]!=scan_day else ""
    st.caption(f"급등 종목 기준 시각: {scan_time}{previous} · 장중 포착 당시 등락률")
    head = st.columns(3)
    head[0].metric("📰 장 시작 전 뉴스", f"{len(pre_items)}건" if pre else "미확인",
                   help="전날 15:30 ~ 당일 08:45 창에서 잡은 호재성 공시·특징주 뉴스")
    head[1].markdown(_radar_card_html("⚡ 급등 초기 (A안)", a_rows, bool(scanned) and isinstance((live or {}).get("A"),list)), unsafe_allow_html=True)
    head[2].markdown(_radar_card_html("⚡ 강한 급등 (B안)", b_rows, bool(scanned) and isinstance((live or {}).get("B"),list)), unsafe_allow_html=True)

    # 🔀 기존 매수 판정(🟢 매수·🟡 관심)과 급등 A/B 양쪽에 걸린 종목은 둘 다 놓치지 않게 모아 보여 준다.
    shared = overlap_rows(buy_badges, live)
    if shared:
        st.warning("🔀 기존 매수 판정과 🔥 급등 레이더에 **둘 다** 걸린 종목 "
                   + f"{len(shared)}개 — 같은 종목을 두 전략에서 각각 확인하세요. "
                   + " · ".join(f"{row['종목']}({row['코드']}) {row[OVERLAP_COLUMN]}" for row in shared))
        st.dataframe(pd.DataFrame(shared), hide_index=True, use_container_width=True,
                     key=_key("theme_radar_shared"))

    # ── 1) 장전 뉴스·공시 ─────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("📰 장 시작 전 주목할 종목")
    window = (pre or {}).get("window") or {}
    pool = (pre or {}).get("pool") or {}
    if window:
        st.caption(f"수집 구간 {str(window.get('from',''))[5:16].replace('T',' ')} ~ "
                   f"{str(window.get('to',''))[5:16].replace('T',' ')} · 감시 풀 {pool.get('pool_size','—')}종목"
                   f"(전일 거래대금·급등 상위 + 뉴스 언급) · 출처: 네이버 증권 공시·뉴스 · {pre_source}")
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
        st.info("이 구간에 잡힌 호재성 공시·뉴스가 없습니다. "
                "(공시·뉴스 원천이 비었거나, 감시 풀 밖 종목일 수 있습니다.)")
    sources = (pre or {}).get("sources") or {}
    if sources.get("dart") and sources.get("dart") != "ok":
        st.caption("전체 공시 조회가 연결되지 않아 현재는 확인 대상 종목의 뉴스·공시만 보여줍니다.")

    # ── 2) 장중 수급·돌파 ────────────────────────────────────────────────
    st.markdown("---")
    title_left, title_right = st.columns([3, 1])
    title_left.subheader("⚡ 장중 급등 종목")
    session = (live or {}).get("session") or "—"
    title_left.caption(f"{session} · 확인 대상 {(live or {}).get('universe_count','—')}종목 · "
                       f"검토 후보 {(live or {}).get('pool','—')}종목 · 종목 목록 기준일 "
                       f"{(live or {}).get('universe_hist_through','—')}")
    if title_right.button("🔄 지금 스캔", use_container_width=True, key=_key("theme_radar_scan_now"),
                          help="장중에만 의미 있습니다(3~5초). 평일 09:25 자동 스캔이 기본입니다."):
        try:
            with st.spinner("현재 시세로 스캔 중…"):
                import theme_radar
                st.session_state["theme_radar_live"] = theme_radar.scan_now(write=False)
            # 헤더 지표·표 머리글까지 새 스캔 기준으로 다시 그린다.
            st.rerun()
        except Exception as exc:  # noqa: BLE001 - 화면은 절대 멈추지 않는다
            st.error(f"스캔 실패({type(exc).__name__}). 잠시 뒤 다시 시도하거나 09:25 자동 스캔 결과를 보세요.")
    if st.session_state.get("theme_radar_live"):
        live = st.session_state["theme_radar_live"]
        scanned = str(live.get("scanned_at") or scanned)
        a_rows = live.get("A") or []
        b_rows = live.get("B") or []
        bands_map = radar_bands(live)
        live_source = "방금 스캔"

    today = datetime.now(KST).date().isoformat()
    if scanned and scanned[:10] != today:
        st.warning(f"이 표는 {scanned[:10]} 스캔 결과입니다(오늘 스캔 없음). "
                   "'지금 스캔'을 누르거나 09:25 자동 스캔을 기다리세요.")

    st.markdown("**A안 · 급등 초기 종목** — 주가 +4~18%, 하루 환산 거래량이 최근 20일 평균의 5배 이상, 최근 20일 최고가 돌파, 거래대금 100억 원 이상")
    if a_rows:
        st.dataframe(
            _intraday_frame(a_rows, buy_badges=buy_badges, bands=bands_map),
            hide_index=True, use_container_width=True, key=_key("theme_radar_a"),
            column_config={
                "코드": st.column_config.TextColumn("코드", width="small"),
                "등락률": st.column_config.NumberColumn("등락률", format="%+.1f%%"),
                "현재가": st.column_config.NumberColumn("현재가", format="%d원"),
                "거래대금(억)": st.column_config.NumberColumn("거래대금(억)", format="%d"),
                "거래량 배수": st.column_config.NumberColumn("거래량 배수", format="%.1f배"),
                "손절(−5%)": st.column_config.NumberColumn("손절(−5%)", format="%d원"),
            },
        )
        st.caption("C안은 4~10% 오른 종목을 3~5거래일 지켜보는 연구용 기준입니다. 과거 140건의 5거래일 평균 수익률 +2.0%는 실제 미래 수익이 아닙니다.")
    else:
        st.caption("지금 조건에 맞는 A안 종목이 없습니다. (없는 날이 정상입니다.)")

    st.markdown("**B안 · 강하게 오르는 종목** — 주가 +7~22%, 거래대금 상위 50위, 최근 5일 중 첫 급등")
    if b_rows:
        st.dataframe(
            _intraday_frame(b_rows, show_rank=True, buy_badges=buy_badges, bands=bands_map),
            hide_index=True, use_container_width=True, key=_key("theme_radar_b"),
            column_config={
                "코드": st.column_config.TextColumn("코드", width="small"),
                "등락률": st.column_config.NumberColumn("등락률", format="%+.1f%%"),
                "현재가": st.column_config.NumberColumn("현재가", format="%d원"),
                "거래대금(억)": st.column_config.NumberColumn("거래대금(억)", format="%d"),
                "거래대금 순위": st.column_config.NumberColumn("순위", format="%d위"),
                "거래량 배수": st.column_config.NumberColumn("거래량 배수", format="%.1f배"),
                "손절(−5%)": st.column_config.NumberColumn("손절(−5%)", format="%d원"),
            },
        )
        st.caption("다음 거래일 움직임을 보는 참고용입니다. 과거 연구 승률은 50~56%, 5거래일 수익은 마이너스였습니다.")
    else:
        st.caption("지금 조건에 맞는 B안 종목이 없습니다.")

    with st.expander("선정 기준과 주의사항", expanded=False):
        st.markdown(
            "- 등락률은 **현재가 ÷ 직전 거래일 종가**로 직접 계산합니다. FDR 목록의 `전일대비` 값은 "
            "일봉 종가 계산과 12.8% 종목에서 1%p 넘게 어긋나 쓰지 않습니다.\n"
            "- **09:25 스캔이 결정적**입니다. 13:00 이후에는 이미 +20%를 넘겨 밴드 밖으로 나간 종목이 많고, "
            "시초부터 +26~30%로 출발한 종목(시초 갭)은 이 레이더로 원리적으로 잡히지 않습니다.\n"
            "- 거래량 배수는 09:25처럼 이른 시각에 **하루 환산 배수**(현재 거래량 × 390분/경과분)로 비교합니다.\n"
            "- 2026-09-01~12-08 백테스트에서는 A안 추격(D+1 ~ D+5)이 마이너스, **C안(초입 4~10%)만 D+5 +2.0%**였습니다. "
            "표본 140건·한 구간이라 매수 승률 보증이 아니며, 손절 −5%는 참고선입니다.\n"
            "- 장전 공시·뉴스는 **감시 풀(전일 거래대금·급등 상위 + 뉴스 언급 종목)** 안에서만 찾습니다. "
            "DART 시장 전체 공시는 이 서버에서 접속이 막혀(키 미연결) 제목 키워드로 분류한 참고 목록입니다."
        )
