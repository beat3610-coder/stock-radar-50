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


# ── 표 만들기 ───────────────────────────────────────────────────────────────
def _intraday_frame(rows: list[dict], show_rank: bool = False) -> pd.DataFrame:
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
    return out


def _premarket_frame(items: list[dict]) -> pd.DataFrame:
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
    return pd.DataFrame(rows)


def _metric_line(st, label: str, value: str) -> None:
    st.markdown(f"**{label}** · {value}")


def _recompute(st):
    """'지금 스캔' 결과를 세션에서 꺼내 표에 쓸 값으로 만든다."""
    fresh = st.session_state.get("theme_radar_live")
    if not fresh:
        return None
    return fresh


# ── render ──────────────────────────────────────────────────────────────────
def render(st) -> None:
    st.subheader("🔥 테마·급등 레이더")
    st.caption("장전 재료(08:45)와 장중 수급·돌파(09:25)를 따로 보여 줍니다. "
               "기존 `🟢 매수`(200종목 B+D+E + S+, 70%대는 연구값)와 **별도**인 장중 레이더이며, "
               "매수 승률을 보장하지 않습니다.")

    pre, pre_source = load_payload("premarket-news-latest.json")
    live, live_source = load_payload("theme-radar-latest.json")

    pre_items = (pre or {}).get("items") or []
    if st.session_state.get("theme_radar_live"):
        live = st.session_state["theme_radar_live"]
        live_source = "방금 스캔"
    a_rows = (live or {}).get("A") or []
    b_rows = (live or {}).get("B") or []

    head = st.columns(4)
    head[0].metric("📰 장전 재료", f"{len(pre_items)}건",
                   help="전날 15:30 ~ 당일 08:45 창에서 잡은 호재성 공시·특징주 뉴스")
    head[1].metric("⚡ 장중 A안(초입)", f"{len(a_rows)}건")
    head[2].metric("⚡ 장중 B안(모멘텀)", f"{len(b_rows)}건")
    scanned = str((live or {}).get("scanned_at") or "")
    head[3].metric("기준 시각", scanned[5:16].replace("T", " ") if scanned else "—",
                   help=f"출처: {live_source} · 스캔 파일 기준")

    # ── 1) 장전 뉴스·공시 ─────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("📰 장전 뉴스·공시 주목주")
    window = (pre or {}).get("window") or {}
    pool = (pre or {}).get("pool") or {}
    if window:
        st.caption(f"수집 구간 {str(window.get('from',''))[5:16].replace('T',' ')} ~ "
                   f"{str(window.get('to',''))[5:16].replace('T',' ')} · 감시 풀 {pool.get('pool_size','—')}종목"
                   f"(전일 거래대금·급등 상위 + 뉴스 언급) · 출처: 네이버 증권 공시·뉴스 · {pre_source}")
    if pre_items:
        st.dataframe(
            _premarket_frame(pre_items), hide_index=True, use_container_width=True,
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
        st.caption(f"※ 시장 전체 공시(DART) 경로: {sources.get('dart')} — 지금은 감시 풀 종목의 공시만 봅니다.")

    # ── 2) 장중 수급·돌파 ────────────────────────────────────────────────
    st.markdown("---")
    title_left, title_right = st.columns([3, 1])
    title_left.subheader("⚡ 장중 수급·돌파 레이더")
    session = (live or {}).get("session") or "—"
    title_left.caption(f"{session} · 감시 {(live or {}).get('universe_count','—')}종목 · "
                       f"후보군 {(live or {}).get('pool','—')}종목 · 유니버스 기준일 "
                       f"{(live or {}).get('universe_hist_through','—')}")
    if title_right.button("🔄 지금 스캔", use_container_width=True,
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
        live_source = "방금 스캔"

    today = datetime.now(KST).date().isoformat()
    if scanned and scanned[:10] != today:
        st.warning(f"이 표는 {scanned[:10]} 스캔 결과입니다(오늘 스캔 없음). "
                   "'지금 스캔'을 누르거나 09:25 자동 스캔을 기다리세요.")

    st.markdown("**A안 · 초입 돌파형** — 등락률 +4~18% · 거래량 20일 평균 5배 · 20일 신고가 · 거래대금 100억↑")
    if a_rows:
        st.dataframe(
            _intraday_frame(a_rows), hide_index=True, use_container_width=True,
            column_config={
                "코드": st.column_config.TextColumn("코드", width="small"),
                "등락률": st.column_config.NumberColumn("등락률", format="%+.1f%%"),
                "현재가": st.column_config.NumberColumn("현재가", format="%d원"),
                "거래대금(억)": st.column_config.NumberColumn("거래대금(억)", format="%d"),
                "거래량 배수": st.column_config.NumberColumn("거래량 배수", format="%.1f배"),
                "손절(−5%)": st.column_config.NumberColumn("손절(−5%)", format="%d원"),
            },
        )
        st.caption("C안(3~5일 보유)은 초입 4~10% 구간만 해당합니다. 백테스트 D+5 +2.0%(140건)는 "
                   "한 구간 연구값이며 확정 성과가 아닙니다.")
    else:
        st.caption("지금 조건에 맞는 A안 종목이 없습니다. (없는 날이 정상입니다.)")

    st.markdown("**B안 · 단기 수급 모멘텀(D+1 참고)** — 등락률 +7~22% · 거래대금 상위 50위 · 직전 5일 첫 급등")
    if b_rows:
        st.dataframe(
            _intraday_frame(b_rows, show_rank=True), hide_index=True, use_container_width=True,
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
        st.caption("B안은 다음 날 하루 반등을 노리는 참고용입니다(백테스트 D+1 승률 50~56%, D+5는 마이너스).")
    else:
        st.caption("지금 조건에 맞는 B안 종목이 없습니다.")

    with st.expander("이 화면의 기준과 한계(중요)", expanded=False):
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
