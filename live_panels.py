"""라이브 화면 보조 패널 2종(Streamlit 렌더 전용).

1. `render_screening_breakdown(st, live)` — 첫 화면의 🧮 매수 0건(또는 N건) 이유 분해 카드.
   `data/live-candidates-latest.json`의 `screening_breakdown`을 읽어
   전체 → ① 데이터/시세 미확인 → ② RISK_OFF 보류 → ③ 진입·매수 조건 미달(그중 🟡 관심)
   → ④ 🟢 매수 순서로 한눈에 보여 준다. 분해 필드가 없는 구형 파일은 깨지지 않고 안내만 남긴다.
   게이트·판정은 다시 계산하지 않고 live_screen.py가 저장한 값을 그대로 보여 준다.

2. `render_signal_ledger(st, path=None)` — 📒 실전 신호 기록부 탭.
   `data/live-signal-ledger.json`의 누적 신호와 5·10거래일 결과를 보여 준다.
   실전 🟢 매수 신호가 아직 0건이면 가짜 기록 없이 안내문만 보여 준다.

값이 없거나 파일이 없어도 화면이 멈추지 않게 모두 안내 문구로 폴백한다.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

import live_signal_ledger as ledger_lib

DATA_DIR = Path(__file__).resolve().parent / "data"
LEDGER_PATH = DATA_DIR / "live-signal-ledger.json"

COHORT_LABELS = {"KOSPI": "코스피", "KOSDAQ": "코스닥", "TIGER_ETF": "TIGER ETF", "SOXL": "SOXL"}
STATUS_LABELS = {
    "WAITING_ENTRY": "⏳ 다음 거래일 시초가 대기",
    "TRACKING": "👀 추적 중",
    "CLOSED_TARGET": "🎯 목표 도달",
    "CLOSED_STOP": "🛑 손절 도달",
    "CLOSED_TIME": "⏱ 10거래일 종료",
}
OLD_FILE_TEXT = ("🧮 매수 이유 분해: 이 후보 파일에는 분해 필드가 없어 표시하지 않습니다"
                 "(구형 형식 · 다음 갱신부터 표시).")


def breakdown_of(live):
    """라이브 파일에서 분해 블록을 꺼낸다. 없거나 구형이면 None(폴백)."""
    if not isinstance(live, dict):
        return None
    block = live.get("screening_breakdown")
    if not isinstance(block, dict):
        return None
    if "total_symbols" not in block or "buy_n" not in block:
        return None
    return block


def empty_buy_message():
    return ledger_lib.EMPTY_BUY_MESSAGE


def _esc(value):
    import html
    return html.escape(str(value))


def breakdown_card_html(block, bar_date=None):
    """첫 화면용 요약 카드 HTML. 숫자는 저장된 값을 그대로 쓴다."""
    total = int(block.get("total_symbols") or 0)
    data_n = int(block.get("data_unavailable") or 0)
    regime_n = int(block.get("regime_risk_off") or 0)
    cond_n = int(block.get("conditions_not_met") or 0)
    watch_n = int(block.get("watch_n") or 0)
    buy_n = int(block.get("buy_n") or 0)
    bar = _esc(bar_date or block.get("bar_date") or "—")
    if buy_n == 0:
        head = f"🧮 기준일 🟢 매수 0건 — 이유 분해"
        accent, bg = "#dc2626", "rgba(220,38,38,.08)"
    else:
        head = f"🧮 기준일 🟢 매수 {buy_n:,}건 — 이유 분해"
        accent, bg = "#15803d", "rgba(21,128,61,.08)"
    step_style = ("display:inline-block;padding:5px 10px;margin:3px 0;border-radius:8px;"
                  "background:rgba(100,116,139,.12);font-size:.95rem;")
    arrow = '<span style="opacity:.55;margin:0 6px;">→</span>'
    steps = (
        f'<span style="{step_style}"><b>전체</b> {total:,}</span>{arrow}'
        f'<span style="{step_style}"><b>① 데이터·시세 미확인</b> {data_n:,}</span>{arrow}'
        f'<span style="{step_style}"><b>② RISK_OFF 보류</b> {regime_n:,}</span>{arrow}'
        f'<span style="{step_style}"><b>③ 진입·매수 조건 미달</b> {cond_n:,}'
        f' <small>(그중 🟡 관심 {watch_n:,})</small></span>{arrow}'
        f'<span style="{step_style}"><b>④ 최종 🟢 매수</b> {buy_n:,}</span>'
    )
    return ('<div style="border:2px solid ' + accent + ';border-left-width:9px;border-radius:10px;'
            f'background:{bg};padding:10px 14px;margin:2px 0 8px;">'
            f'<div style="color:{accent};font-weight:800;font-size:1.08rem;">{head}'
            f'<span style="font-weight:600;font-size:.85rem;opacity:.8;margin-left:10px;">'
            f'기준일 {bar} · 전체 {total:,}종목</span></div>'
            f'<div style="margin-top:6px;line-height:1.9;">{steps}</div></div>')


def breakdown_table(block):
    """시장별 분해 표(코스피·코스닥·TIGER ETF·SOXL)."""
    rows = []
    for cohort, entry in (block.get("by_cohort") or {}).items():
        if not isinstance(entry, dict):
            continue
        rows.append({
            "시장": COHORT_LABELS.get(cohort, cohort),
            "기준일": entry.get("bar_date") or "—",
            "시장국면": entry.get("market_regime") or "—",
            "전체": int(entry.get("total_symbols") or 0),
            "① 데이터·시세 미확인": int(entry.get("data_unavailable") or 0),
            "② RISK_OFF 보류": int(entry.get("regime_risk_off") or 0),
            "③ 조건 미달": int(entry.get("conditions_not_met") or 0),
            "그중 🟡 관심": int(entry.get("watch_n") or 0),
            "④ 🟢 매수": int(entry.get("buy_n") or 0),
        })
    return pd.DataFrame(rows)


def render_screening_breakdown(st, live):
    """첫 화면: 🟢 매수 0건(또는 N건) 이유 분해 카드 + 접힌 시장별 상세."""
    if not isinstance(live, dict) or not live:
        return
    block = breakdown_of(live)
    if block is None:
        st.caption(OLD_FILE_TEXT)
        return
    st.markdown(breakdown_card_html(block, bar_date=live.get("signal_bar_date")),
                unsafe_allow_html=True)
    with st.expander("🔎 매수 이유 분해 · 시장별 자세히 보기", expanded=False):
        frame = breakdown_table(block)
        if not frame.empty:
            st.dataframe(frame, hide_index=True, use_container_width=True)
        reasons = block.get("data_unavailable_reasons") or {}
        if reasons:
            st.caption("① 데이터·시세 미확인 사유: "
                       + " · ".join(f"{name} {int(count):,}개" for name, count in reasons.items()))
        watch_breakdown = block.get("watch_breakdown") or {}
        if int(block.get("watch_n") or 0) > 0:
            st.caption("🟡 관심 사유: "
                       + " · ".join(f"{name} {int(count):,}개"
                                    for name, count in watch_breakdown.items() if count))
            detail = block.get("watch_reasons_detail") or {}
            if detail:
                st.caption("세부: " + " · ".join(f"{name} {int(count):,}개"
                                                for name, count in detail.items()))
        regime_raw = int(block.get("regime_blocked_raw_signal_n") or 0)
        if regime_raw:
            st.caption(f"② RISK_OFF 보류 중 진입 패턴(5패턴) 원신호가 났던 종목 {regime_raw:,}개 — "
                       "시장국면이 풀리면 같은 종목이 다시 후보가 됩니다.")
        st.caption("집계 규칙: 전체 = ① 데이터·시세 미확인 + ② RISK_OFF 보류 + "
                   "③ 진입·매수 조건 미달(5패턴 원신호 없음 + 그중 🟡 관심: 원신호는 났지만 "
                   "B+D+E·S+ 4조건 미달) + ④ 최종 🟢 매수. 게이트 기준은 감사와 동일합니다.")


def _fmt_num(value, digits=2, suffix=""):
    if value is None:
        return "—"
    try:
        return f"{float(value):,.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return "—"


def _fmt_signed(value, digits=2, suffix="%"):
    if value is None:
        return "—"
    try:
        return f"{float(value):+.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return "—"


def ledger_summary_table(summary):
    """등급별 요약: 방향 적중과 실제 매수 수익률을 분리해서 보여 준다."""
    rows = []
    for grade in ledger_lib.GRADES:
        block = (summary.get("by_grade") or {}).get(grade) or {}
        d5 = block.get("direction_5d") or {}
        d10 = block.get("direction_10d") or {}
        e10 = block.get("entry_10d") or {}
        rows.append({
            "등급": grade,
            "누적 기록": int(block.get("n") or 0),
            "진입 기준가 확보": int(block.get("with_entry_n") or 0),
            "10일 완료": int(block.get("completed_10d_n") or 0),
            "방향 적중 5일": (None if d5.get("hit_rate_pct") is None
                           else f'{d5["hit_rate_pct"]:.1f}% ({d5.get("hits_n", 0)}/{d5.get("evaluated_n", 0)})'),
            "방향 적중 10일": (None if d10.get("hit_rate_pct") is None
                            else f'{d10["hit_rate_pct"]:.1f}% ({d10.get("hits_n", 0)}/{d10.get("evaluated_n", 0)})'),
            "실제 매수 10일 평균": _fmt_signed(e10.get("avg_return_pct")),
            "실제 매수 10일 승률": (None if e10.get("win_rate_pct") is None
                                else f'{e10["win_rate_pct"]:.1f}% ({e10.get("evaluated_n", 0)}건)'),
            "실제 매수 10일 코스피 대비": _fmt_signed(e10.get("avg_excess_vs_kospi_pct"), suffix="%p"),
            "목표 도달": int(block.get("target_hit_n") or 0),
            "손절 도달": int(block.get("stop_hit_n") or 0),
        })
    return pd.DataFrame(rows).fillna("—")


def ledger_signals_table(signals):
    """누적 신호 목록 표."""
    rows = []
    for record in signals or []:
        if not isinstance(record, dict):
            continue
        outcomes = record.get("outcomes") or {}
        o5 = outcomes.get("5d") if isinstance(outcomes.get("5d"), dict) else {}
        o10 = outcomes.get("10d") if isinstance(outcomes.get("10d"), dict) else {}
        first = record.get("first_event")
        rows.append({
            "신호일": record.get("signal_date") or "—",
            "시장": COHORT_LABELS.get(record.get("cohort"), record.get("cohort") or "—"),
            "종목": f'{record.get("name") or record.get("ticker")} ({record.get("ticker")})',
            "등급": record.get("grade") or "—",
            "패턴": record.get("pattern_label") or record.get("strategy") or "—",
            "신호일 종가": _fmt_num(record.get("signal_close")),
            "진입 기준가(익일 시초)": _fmt_num(record.get("entry_open")),
            "시초 갭": _fmt_signed(record.get("entry_gap_pct")),
            "목표가": _fmt_num(record.get("take")),
            "손절가": _fmt_num(record.get("stop")),
            "경과 거래일": int(record.get("trading_days_tracked") or 0),
            "추적 상태": STATUS_LABELS.get(record.get("tracking_status"),
                                       record.get("tracking_status") or "—"),
            "5일 방향": _fmt_signed(o5.get("direction_return_pct")),
            "5일 진입 수익률": _fmt_signed(o5.get("entry_return_pct")),
            "10일 방향": _fmt_signed(o10.get("direction_return_pct")),
            "10일 진입 수익률": _fmt_signed(o10.get("entry_return_pct")),
            "10일 코스피 대비": _fmt_signed(o10.get("excess_vs_kospi_pct"), suffix="%p"),
            "목표 도달": ("예" if "take" in str(first or "") else ("아니오" if first else "—")),
            "손절 도달": ("예" if "stop" in str(first or "") else ("아니오" if first else "—")),
            "사유": record.get("grade_reason") or "",
        })
    return pd.DataFrame(rows)


def render_signal_ledger(st, path=None, ledger=None):
    """📒 실전 신호 기록부 탭. 기록부가 비어 있어도 가짜 데이터 없이 안내만 보여 준다."""
    if ledger is None:
        target = Path(path) if path else LEDGER_PATH
        from snapshot_loader import load_latest
        ledger = load_latest(target)
    if ledger is None:
        st.warning("기록부 읽기 실패 — 신호 0건으로 집계하지 않습니다.")
        return
    if ledger.get("_refresh_warning"):
        st.warning(ledger["_refresh_warning"])
    st.subheader("📒 실전 신호 기록부 — 매일 자동 기록·추적")
    st.caption("장마감 갱신이 끝나면 그날 새로 포착된 🟢 매수·🟡 관심 신호를 중복 없이 누적하고, "
               "이후 5거래일·10거래일(보유 기준 HOLD_DAYS=10) 종가 수익률·목표/손절 도달·"
               "코스피 대비를 자동 갱신합니다. 방향 적중과 실제 매수 수익률은 분리 집계합니다.")
    signals = (ledger or {}).get("signals") or []
    summary = (ledger or {}).get("summary") or ledger_lib.summarize(signals)
    if not signals:
        st.info(ledger_lib.EMPTY_BUY_MESSAGE + ".")
        st.caption("아직 누적된 🟡 관심 신호도 0건입니다. 실전 신호가 나오기 전에는 기록부에 "
                   "가짜 거래나 임의 수치를 넣지 않습니다.")
        st.caption("기록 규칙: 신호일 종가로 기록 → 다음 거래일 시초가를 진입 기준가로 기록 → "
                   "5·10거래일 뒤 종가 수익률·목표가/손절가 도달(일봉 고가·저가, 같은 날 양쪽이면 손절 우선)·"
                   "같은 기간 코스피 등락률 대비를 자동 갱신. 실제 체결·세금·슬리피지는 별개입니다.")
        return
    buy_n = int(summary.get("buy_n") or 0)
    watch_n = int(summary.get("watch_n") or 0)
    status_counts = summary.get("status_counts") or {}
    tracking_n = int(status_counts.get("TRACKING", 0)) + int(status_counts.get("WAITING_ENTRY", 0))
    closed_n = sum(int(count) for status, count in status_counts.items()
                   if str(status).startswith("CLOSED"))
    columns = st.columns(4)
    columns[0].metric("누적 🟢 매수", f"{buy_n}건")
    columns[1].metric("누적 🟡 관심", f"{watch_n}건")
    columns[2].metric("추적 중", f"{tracking_n}건")
    columns[3].metric("종료(목표·손절·10일)", f"{closed_n}건")
    if buy_n == 0:
        st.info(ledger_lib.EMPTY_BUY_MESSAGE + ".")
    st.caption(f'마지막 갱신 {str(ledger.get("updated_at_kst") or "—")[:16].replace("T", " ")} KST · '
               f'기록 {len(signals)}건 · 실제 신호가 난 날부터 누적되며 과거 신호를 소급해 채우지 않습니다.')
    st.markdown("**등급별 요약 — 방향 적중과 실제 매수 수익률 분리**")
    st.dataframe(ledger_summary_table(summary), hide_index=True, use_container_width=True)
    st.markdown("**누적 신호 목록**")
    st.dataframe(ledger_signals_table(signals), hide_index=True, use_container_width=True)
    st.caption("방향 적중 = 신호일 종가 → h거래일 뒤 종가 상승 여부. 실제 매수 수익률 = "
               "다음 거래일 시초가 → h거래일 뒤 종가 수익률(왕복비용 0.35% 차감 전 기준, 요약 표의 "
               "'실제 매수 10일 평균'은 비용 전). 목표·손절 도달은 일봉 고가·저가 기준이며 같은 날 "
               "양쪽에 닿으면 손절을 먼저 칩니다. 실전 누적 표본이 적을 때는 비율을 확정 성과로 "
               "보지 마세요. 연구·참고용 기록이며 투자 권유가 아닙니다.")


def render_paper_portfolio(st, live):
    """Research-only account; never mixes simulated cash with actual money."""
    st.subheader("🧪 10억 원 가상투자 실험")
    st.caption("단일 가상계좌 10억 · 30거래일 신호 수집 · 각 종목 10거래일 고정 보유 · 실거래 없음")
    if (live or {}).get("paper_portfolio_error"):
        st.warning("가상계좌 갱신 실패: 기존 기록을 보존했습니다. 다음 정상 갱신이 필요합니다.")
    p=(live or {}).get("paper_portfolio")
    if not isinstance(p,dict):
        st.info("아직 검증 가능한 장마감 스냅샷이 없습니다. 첫 정상 갱신 전에는 수익률을 표시하지 않습니다.")
        return
    if p.get("schema")!=2:
        st.info("통합계좌 형식 적용 전 스냅샷입니다. 다음 실제 갱신 후 표시합니다.")
        return
    metrics=p.get("summary") or {}
    total=metrics.get("total") or {}
    c=st.columns(4)
    c[0].metric("가상 평가액",f'{total.get("equity",0):,}원')
    c[1].metric("현금",f'{total.get("cash",0):,}원')
    c[2].metric("누적 수익률",f'{total.get("return_pct",0):+.3f}%')
    c[3].metric("신호 수집",f'{p.get("intake_count",0)}/30 거래일')
    st.caption(f'가상 누적 손익 {total.get("profit",0):+,}원 · 최대낙폭 {total.get("max_drawdown_pct",0):.3f}% · 교차검증 대기 {total.get("pending_verify_n",0)}건')
    st.caption("마지막 기록 "+str(p.get("updated_at_kst") or "—")+" · "+("최종 종료" if p.get("finished") else "중간 결과"))
    rows=[]
    for g in ("매수","관심"):
        m=metrics.get(g) or {}
        rows.append({"구분":g,"보유평가액(원)":m.get("market_value"),"누적투입금(원)":m.get("cumulative_entry_cost"),
                     "실현손익(원)":m.get("realized"),"미실현손익(원)":m.get("unrealized"),
                     "통합원금 대비 기여율(%)":m.get("contribution_pct"),
                     "신호":m.get("signals_n"),"검증 대기":m.get("pending_verify_n"),"보유":m.get("open_n"),"청산":m.get("closed_n"),
                     "수익 청산":m.get("wins"),"미체결":m.get("skipped_n"),"시세 결측 보유":m.get("stale_valuation_n")})
    st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
    records=list((p.get("signals") or {}).values())
    if records:
        display=[{"신호일":r.get("signal_date"),"등급":r.get("grade"),"종목":r.get("name"),
                  "시장":r.get("cohort"),"상태":r.get("status"),"사유":r.get("reason"),
                  "가상 진입일":r.get("entry_date"),"수량":r.get("shares"),"투입(원)":r.get("cost"),
                  "청산일":r.get("exit_date"),"실현손익(원)":r.get("profit")} for r in records]
        st.dataframe(pd.DataFrame(display),hide_index=True,use_container_width=True)
    else:
        st.info("기록된 신규 신호 없음. 정상 스캔 여부와 데이터 결측은 별도로 확인하세요.")
    st.caption("하루 통합 최대 1억원, 종목당 평가액 2% 이하, 매수:관심 2:1 가중 배분. 등급과 무관하게 동일 종목 중복 매수 금지. "
               "개장 전 시세 교차검증 완료 필요, 시초가 ±4% 이내·10번째 거래일 종가, 왕복 0.35% 비용 가정. 동일 시초가에 체결된다는 연구용 가정이며 실제 체결·세금·환율·유동성은 다릅니다. "
               "미국 종목은 직전 유효 일별 환율로 원화 평가, 결측은 미체결/평가 경고로 기록. 기존 전략의 목표/손절 성과와 별도입니다.")


def render_freshness(st, live, now=None):
    """Per-market reference dates, current KRX close staleness and failure counts."""
    if not isinstance(live,dict):
        st.warning("종가 신호 파일 없음 — 오늘 0건으로 해석하면 안 됩니다.")
        return
    from paper_portfolio import _asof
    from market_sessions import latest_closed_session
    n=_asof(now)
    if live.get("_refresh_warning"):
        st.warning(live["_refresh_warning"])
    parts=[]
    stale=[]
    for cohort,block in (live.get("cohorts") or {}).items():
        day=block.get("signal_bar_date")
        parts.append(f"{COHORT_LABELS.get(cohort,cohort)} {day or '결측'}")
        try:
            expected=latest_closed_session(cohort,n)
        except Exception:
            expected=None
        if expected is None or str(day)!=expected:
            stale.append(f"{COHORT_LABELS.get(cohort,cohort)} (예정 {expected or '미확인'})")
    if stale:
        st.warning("최신 장마감 기준 미확인: "+", ".join(stale)+" · 이전 결과로 오늘 매수 여부를 판단하지 마세요. (휴장일/갱신 중 포함)")
    st.caption("시장별 신호 기준일: "+" · ".join(parts)+" | 파일 생성 "+str(live.get("generated_at_kst") or "미확인")[:19]
               +" | 현재 파일 시세 실패 "+str(len(live.get("price_errors") or {}))+"건")
