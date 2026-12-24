import json
from pathlib import Path
from access_control import enforce_access, access_mode
from trade_plan import position_sizing
from signal_playbook import playbook
from position_decision import position_review
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from universe import get_universe
from engine import compute,evaluate
from providers import get_prices,get_flows,verify_recent_close
from bde_dashboard import (load_summary as load_bde_summary,load_live as load_bde_live,
                           render as render_bde)
import signal_badge
import quote_gate
import elite_badge
import us_research_badge
import us_live_quotes
import theme_radar_panel
import live_panels

import audit_runtime
audit_runtime.ensure_started()

# 화면 다이어트 원칙: 기본 표에는 매매 판단에 바로 쓰는 핵심 열만 보여준다(현재가·1년 최고가·1년 최저가 포함).
# 나머지 진단·산정 근거 열은 계산·CSV·세션 상태에 그대로 남기고 화면에서만 접는다.
CORE_DISPLAY_COLUMNS=("구분","종목","매매 판단","종가","1년 최고가","1년 최저가",
                      "전일대비 %","통합 목표가","손절 참고","기대손익비(R)","점수")

def dark_theme():
    """지금 화면 테마가 다크인지. 배지 배경·글자색 대비를 여기에 맞춘다."""
    try:
        return str(st.context.theme.type).lower()=="dark"
    except Exception:
        return False

def core_detail_columns(columns):
    """표시 대상 열 목록을 (핵심 열, 상세 열)로 나눈다. 순서는 원래 열 순서를 따른다."""
    core=[col for col in CORE_DISPLAY_COLUMNS if col in columns]
    return core,[col for col in columns if col not in core]

def display_frame(frame,formats=None):
    """표에 그릴 사본과, 사본에서 직접 마무리한 열 목록을 돌려준다.

    Streamlit은 자료형이 object인 열의 빈값을 '—'가 아니라 'None' 글자로 그린다. 그래서
    숫자와 빈값만 있는 열을 숫자형으로 되돌리고, 빈값이 남은 열은 여기서 '—' 문자로 채운다.
    이렇게 하면 표에 'None'이 남지 않는다. 원본 df·세션 상태·CSV는 건드리지 않는다.
    """
    view=frame.copy()
    for col in view.columns:
        if view[col].dtype==object:
            numeric=pd.to_numeric(view[col],errors="coerce")
            if numeric.notna().sum()==view[col].notna().sum():
                view[col]=numeric
    finished=[]
    for col,spec in (formats or {}).items():
        if col not in view.columns or not view[col].isna().any():
            continue
        fmt=spec if callable(spec) else (lambda pattern: (lambda v: pattern.format(v)))(spec)
        view[col]=["—" if pd.isna(v) else fmt(v) for v in view[col]]
        finished.append(col)
    return view,finished
    return view

st.set_page_config(page_title="STOCK RADAR | 투자분석",page_icon="📈",layout="wide")
# Gate before loading universe or any third-party data for private customers.
enforce_access(st)
# Premium compact dashboard: presentation only; existing signals and data are unchanged.
st.markdown("""<style>
.block-container{padding-top:1.2rem;padding-bottom:3rem;max-width:1450px}
.stApp{font-family:system-ui,-apple-system,"Malgun Gothic","Noto Sans KR",sans-serif}
[data-testid="stHeading"] h1{font-size:clamp(1.65rem,3vw,2.55rem);letter-spacing:-.045em;font-weight:850}
.sr-hero{background:linear-gradient(125deg,#09172c,#142f50 70%,#173954);border:1px solid #2b4861;border-radius:22px;
 box-shadow:0 12px 30px #07172b24;color:#f5f7fa;padding:22px 24px;position:relative;overflow:hidden}
.sr-hero::before{content:"";position:absolute;width:220px;height:220px;right:-80px;top:-120px;border:1px solid #d6ba7844;border-radius:50%;pointer-events:none}
.sr-overline{font-size:12px;font-weight:750;color:#e6c984;letter-spacing:.07em}
.sr-hero-title{font-size:clamp(1.25rem,2.7vw,1.8rem);font-weight:850;margin:5px 0 8px;letter-spacing:-.035em;line-height:1.3}
.sr-markets{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:7px;margin:8px 0 11px}
.sr-market{display:flex;flex-direction:column;gap:3px;padding:8px 10px;background:#18334d;border:1px solid #3b5268;border-radius:10px;min-width:0;overflow-wrap:anywhere}
.sr-market span{font-size:12px;color:#cbd7e5}.sr-market b{font-size:15px;color:#f4f8ff}
.sr-dates{font-size:12px;line-height:1.5;color:#c9d8e8;display:flex;flex-wrap:wrap;gap:8px 16px}
.sr-pill{display:inline-flex;align-items:center;gap:6px;border-radius:999px;background:#213c55;border:1px solid #466078;padding:4px 9px;color:#dee8f5;font-size:12px}
.sr-pill.sr-warn{background:#4b3a2a;border-color:#a7864c;color:#f7dfa0}
.sr-kpis{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin-top:15px}
.sr-kpi{background:#1b3653;border:1px solid #3b5268;border-radius:15px;padding:13px 15px;min-width:0}
.sr-kpi-label{font-size:13px;color:#cbd7e5;font-weight:650}
.sr-kpi strong{display:block;font-size:clamp(1.6rem,3.7vw,2.25rem);line-height:1.3;font-weight:850;font-variant-numeric:tabular-nums;color:#f4f8ff;letter-spacing:-.04em;overflow-wrap:anywhere}
.sr-kpi.buy strong{color:#67e8bb}.sr-kpi.watch strong{color:#f6d483}
.sr-kpi-note{font-size:11px;color:#b6c6d8;line-height:1.4;margin-top:3px}
.sr-soxl{border-radius:15px;border:1px solid #526b86;background:linear-gradient(110deg,#112843,#1a3553);color:#fff;padding:14px 17px;
 display:flex;align-items:center;justify-content:space-between;gap:14px;flex-wrap:wrap}
.sr-soxl-label{font-size:12px;color:#e6c984;letter-spacing:.03em;font-weight:750}
.sr-soxl strong{font-size:24px;line-height:1.2;color:#f7fafc;font-weight:820;letter-spacing:-.035em}
.sr-soxl small{font-size:12px;color:#cfdeec;display:block;line-height:1.55}
[data-testid="stMetric"]{padding:14px;border:1px solid #64748b38;border-radius:15px}
div[data-testid="stExpander"]{border-radius:13px}
div[data-testid="stExpander"] summary p{font-weight:650!important}
[data-testid="stTabs"] [role="tablist"]{gap:5px;padding:4px 0 7px;border-radius:10px}
[data-testid="stTabs"] [role="tab"]{border-radius:9px;padding:9px 12px;font-weight:700}
[data-testid="stLinkButton"] a{background:#173652;color:#fff;border:1px solid #526b86;border-radius:12px;font-weight:750;min-height:42px}
[data-testid="stLinkButton"] a:hover{background:#22496e;color:#fff;border-color:#d6ba78}
@media(max-width:680px){.block-container{padding:1rem .8rem 2rem}.sr-hero{border-radius:17px;padding:15px 13px}.sr-markets{grid-template-columns:repeat(2,minmax(0,1fr))}.sr-market{flex-direction:row;align-items:center;justify-content:space-between}
.sr-kpis{grid-template-columns:repeat(2,minmax(0,1fr));gap:7px;margin-top:12px}.sr-kpi{padding:10px 11px}.sr-kpi:last-child{grid-column:1/-1}
.sr-kpi:last-child strong{display:inline-block;font-size:1.4rem;margin-right:8px}.sr-kpi-label{font-size:12px}.sr-kpi-note{font-size:11px}
.sr-soxl{padding:12px 13px}.sr-soxl strong{font-size:21px}.sr-dates{gap:6px 10px}.sr-hero-title{margin-top:4px}}
</style>""", unsafe_allow_html=True)
st.title("📈 STOCK RADAR")
bde_summary=load_bde_summary()
bde_live=load_bde_live()

def render_dashboard_hero(live):
    from html import escape
    from bde_dashboard import market_regimes
    def h(x): return escape(str(x))
    live=live or {}
    regime, market_map = market_regimes(live)
    words={"RISK_OFF":"위험","NEUTRAL":"중립","RISK_ON":"상승","UNKNOWN":"미확인"}
    market_tags="".join(f'<div class="sr-market"><span>{h(k)}</span><b>{h(words.get(v,"미확인"))}</b></div>' for k,v in market_map.items())
    if not market_tags:market_tags='<div class="sr-market">시장 자료 미확인</div>'
    breakdown=live.get("screening_breakdown") or {}
    cohorts=live.get("cohorts") or {}
    blocks=[cohorts.get(c) or {} for c in ("KOSPI","KOSDAQ","TIGER_ETF","SOXL")]
    def count(v):
        return v if isinstance(v,int) and not isinstance(v,bool) and v>=0 else None
    buy=count(breakdown.get("buy_n"))
    watch=count(breakdown.get("watch_n"))
    # Old-format snapshots can still prove no signal when every known cohort has
    # an explicitly recorded zero raw signal and an explicitly empty signal list.
    # Never infer a current zero from a missing value.
    zero_raw=all(count(b.get("raw_signal_n"))==0 and b.get("today_signals")==[] for b in blocks)
    if zero_raw:
        if buy is None:buy=0
        if watch is None:watch=0
    total=count(breakdown.get("total_symbols"))
    missing=count(breakdown.get("data_unavailable"))
    checked=count(breakdown.get("valid_symbols"))
    if checked is None:
        observed=[count((b.get("diagnostics") or {}).get("symbols_checked")) for b in blocks]
        if all(v is not None for v in observed):checked=sum(observed)
    us=live.get("us_research") or {}
    verdicts=us.get("verdicts")
    excluded=us.get("missing")
    def tickers(rows):
        if not isinstance(rows,list):return None
        codes=[r.get("ticker") for r in rows if isinstance(r,dict)]
        return set(codes) if len(codes)==len(rows) and all(isinstance(t,str) and t for t in codes) and len(set(codes))==len(codes) else None
    uv,um=tickers(verdicts),tickers(excluded)
    us_ok=us.get("status")=="ok" and uv is not None and um is not None and not (uv&um) and len(uv)+len(um)==100
    core_ok=total is not None and checked is not None and missing is not None and total==checked+missing
    if core_ok and us_ok:
        coverage_label="전체 분석 대상"
        coverage=total+len(uv)+len(um)
        coverage_note=f"분석 완료 {checked+len(uv):,} · 제외 {missing+len(um):,}"
        coverage_detail=f"정예 전략 {checked:,}/{total:,} · 나스닥 연구 {len(uv):,}/100"
    else:
        coverage_label="정예 전략 분석 대상" if total is not None else "정예 전략 확인 종목"
        coverage=total if total is not None else checked
        coverage_note=f"분석 완료 {checked if checked is not None else '미확인'} · 제외 {missing if missing is not None else '미확인'}"
        coverage_detail=f"나스닥 연구 {len(uv):,}/100" if us_ok else "나스닥 연구 집계 미확인"
    def value(v,suffix):
        return f"{v:,}{suffix}" if v is not None else "미확인"
    stale=False
    try:
        from market_sessions import latest_closed_session
        for c in ("KOSPI","KOSDAQ","TIGER_ETF","SOXL"):
            if (cohorts.get(c) or {}).get("signal_bar_date") != latest_closed_session(c):
                stale=True
    except Exception: stale=True
    if live.get("_refresh_warning"): stale=True
    source="정예 전략 종가 미반영" if stale else "정예 전략 최신 종가 기준"
    cls=" sr-warn" if stale else ""
    note="정예 전략 · 이전 자료" if stale else "정예 전략 기준"
    kr_dates={b.get("signal_bar_date") for b in blocks[:3]}
    kr_date=next(iter(kr_dates)) if len(kr_dates)==1 else None
    us_date=blocks[3].get("signal_bar_date")
    dates=f'국내 {str(kr_date)[5:10]} · SOXL {str(us_date)[5:10]}' if kr_date and us_date else "시장별 기준일은 시세 갱신 내역에서 확인"
    nd_date=(us.get("index") or {}).get("bar_date")
    try:
        expected_us=latest_closed_session("NASDAQ100")
        nd_fresh=bool(us_ok and nd_date==expected_us and all(r.get("signal_date")==expected_us for r in verdicts))
    except Exception:nd_fresh=False
    nd_note=f"나스닥 {str(nd_date)[5:10]}" if nd_date else "나스닥 날짜 미확인"
    nd_note+= " · 최신 종가" if nd_fresh else " · 최신 자료 미확인"
    watched=[]
    import math
    for b in blocks:
        if (b.get("diagnostics") or {}).get("market_regime") in (None,"RISK_OFF"):continue
        for row in b.get("today_signals") or []:
            if not isinstance(row,dict) or row.get("quote_blocked") or not row.get("ticker") or row.get("signal_date")!=b.get("signal_bar_date"):continue
            accepted=((row.get("stages") or {}).get("B+D+E") or {}).get("accepted") is True
            elite=row.get("elite") or {}
            if accepted and elite.get("s_plus") is True:continue
            details=[]
            if accepted:
                details.append("기본 기준 통과")
                failed=[]
                if elite.get("near_high") is False:failed.append("최근 최고가")
                if elite.get("volume_strong") is False:
                    ratio=elite.get("volume_ratio")
                    failed.append(f"거래량 평균 {ratio:.2f}배(기준 2배)" if isinstance(ratio,(int,float)) and math.isfinite(ratio) else "거래량")
                if elite.get("inst_buy") is False:
                    fallback=elite.get("inst_buy_d1_fallback")
                    fallback_note=(f"(D-1_FALLBACK: 당일 수급 미공표, 직전 확정치 {fallback:+.2e})"
                                   if isinstance(fallback,(int,float)) and math.isfinite(fallback) else "")
                    failed.append("기관 순매수"+fallback_note)
                if elite.get("rsi_band") is False:failed.append("RSI")
                details.append(" · ".join(failed)+" 미달" if failed else "추가 매수 기준 미충족")
            else:details.append("기본 매수 기준 미충족 또는 자료 부족")
            watched.append((row.get("name") or row["ticker"]," / ".join(details)))
    watch_list=""
    if watch and len(watched)==watch:
        watch_list="".join(f'<div style="margin-top:6px;line-height:1.4;"><b>{h(name)}</b><br><span style="font-size:.83rem;">{h(reason)}</span></div>' for name,reason in watched)
    elif watch:watch_list='<div style="margin-top:6px;">종목별 판정 세부 자료 미확인</div>'
    general=live.get("general_watch")
    general=general if isinstance(general,dict) else {}
    combined=count(general.get("combined_watch_count"))
    extra=count(general.get("general_only_count"))
    general_checked=count(general.get("checked"))
    general_total=count(general.get("total"))
    general_groups=general.get("groups") or {}
    general_fresh=False
    try:
        group_dates_ok=bool(general_groups) and all(
            g.get("signal_date")==latest_closed_session("NASDAQ100" if c=="US" else c)
            for c,g in general_groups.items())
        general_fresh=bool(group_dates_ok and not live.get("_refresh_warning"))
    except Exception:
        general_fresh=False
    general_usable=(general.get("status") in ("ok","partial") and combined is not None and
                    extra is not None and general_checked is not None and general_total is not None)
    if general_usable:
        watch_label="관심 종목" if general.get("status")=="ok" else "확인된 관심 종목"
        watch_value=combined
        watch_note=f"정예 {value(watch,'')} · 일반 추가 {extra:,}"
        watch_note+=f" · 일반 분석 {general_checked:,}/{general_total:,}"
        if not general_fresh or stale:watch_note+=" · 이전 자료"
    else:
        watch_label="정예 관심 종목"
        watch_value=watch
        watch_note=f"{note} · 일반 관심 미확인"
    st.markdown(f"""<div class="sr-hero">
      <div class="sr-overline">투자 브리핑</div>
      <div class="sr-hero-title">시장 상황</div>
      <div class="sr-markets">{market_tags}</div>
      <div class="sr-dates"><span class="sr-pill{cls}">{h(source)}</span><span>{h(dates)}</span><span>{h(nd_note)}</span></div>
      <div class="sr-kpis">
        <div class="sr-kpi buy"><div class="sr-kpi-label">매수 후보</div><strong>{h(value(buy,"건"))}</strong><div class="sr-kpi-note">{h(note)}</div></div>
        <div class="sr-kpi watch"><div class="sr-kpi-label">{h(watch_label)}</div><strong>{h(value(watch_value,"건"))}</strong><div class="sr-kpi-note">{h(watch_note)}</div>{watch_list}</div>
        <div class="sr-kpi"><div class="sr-kpi-label">{h(coverage_label)}</div><strong>{h(value(coverage,"종목"))}</strong><div class="sr-kpi-note">{h(coverage_note)}</div><div class="sr-kpi-note">{h(coverage_detail)}</div></div>
      </div>
      </div>""",unsafe_allow_html=True)
    if general_usable:
        with st.expander("일반 관심 종목 자세히 보기",expanded=False):
            st.caption("수동 분석표와 같은 엔진·배지 기준을 적용한 자동 종가 분석입니다. 시세·수급 원천이나 시점은 다를 수 있습니다. 정예 매수 전략 실전 기록과 별개입니다.")
            if not general_fresh or stale:st.warning("이전 분석 자료입니다.")
            if general.get("status")=="partial":st.caption(f"확인된 {general_checked:,}/{general_total:,}종목 기준입니다.")
            if general.get("quote_budget_excluded"):
                st.caption(f"추가 교차검증 시간 한도로 {general['quote_budget_excluded']:,}개 후보는 검증 보류했습니다. 가상투자에 편입하지 않습니다.")
            detailed=[]
            for c,g in general_groups.items():
                for row in g.get("rows") or []:
                    detailed.append({"시장":c,"종목":row.get("name") or row.get("ticker"),
                        "코드":row.get("ticker"),"기준일":row.get("signal_date"),
                        "구분":"기존 일반 관심" if row.get("general_kind")=="raw_watch" else "일반 매수→관심",
                        "이유":row.get("reason"),
                        "가상투자 검증":"통과(신호 검증 단계)" if row.get("paper_eligible") else "보류"})
            if detailed:
                st.dataframe(detailed,hide_index=True,use_container_width=True)
                st.caption("가상투자는 정예 신호와 같은 날짜·종목이면 중복으로 편입하지 않습니다. 신호 검증 통과는 실제 가상 체결 완료가 아닙니다.")
            else:st.caption("확인한 일반 관심 종목이 없습니다.")
    return stale

market_data_stale=render_dashboard_hero(bde_live)
st.link_button("10억 가상투자 연구실 바로가기 ↗", "https://paper-investment-1b.plushcliff10.chatgpt.site")
# 🇺🇸 미국장 실시간 시세(프리·정규·애프터·야간): 야간 급락 경고와 나스닥100 연구 재계산에 쓴다.
# 조회 실패·시간 초과는 화면을 멈추지 않고 '판정 불가'로만 남긴다(경고를 지어내지 않는다).
@st.cache_data(ttl=120,show_spinner=False)
def us_live_snapshot():
    try:return us_live_quotes.fetch_quotes()
    except Exception as exc:return us_live_quotes.empty_snapshot(f"{type(exc).__name__}: {str(exc)[:120]}")

@st.cache_data(ttl=90,show_spinner=False)
def us_quotes_for(codes):
    """연구 실시간 재계산에 쓸 종목 시세(종목 수를 제한해 가볍게 조회한다)."""
    try:return us_live_quotes.fetch_quotes(list(codes))
    except Exception as exc:return us_live_quotes.empty_snapshot(f"{type(exc).__name__}: {str(exc)[:120]}")

def us_live_state():
    try:return us_live_snapshot()
    except Exception as exc:return us_live_quotes.empty_snapshot(f"{type(exc).__name__}: {str(exc)[:120]}")

us_live=us_live_state()
us_live=us_live_quotes.apply_verified_regular_closes(us_live,bde_live)
def render_soxl_focus(snapshot):
    from html import escape
    q=((snapshot or {}).get("quotes") or {}).get("SOXL") or {}
    def safe(v):return escape(str(v))
    def dollar(v):
        try:
            n=float(v)
            return f"$ {n:,.2f}" if math.isfinite(n) and n>0 else "—"
        except (TypeError,ValueError):return "—"
    import math
    close=dollar(q.get("regular_close"))
    current=dollar(q.get("price")) if q.get("is_live") else "—"
    pct=q.get("price_change_pct") if q.get("is_live") else None
    try: pct_text=f" · {float(pct):+.2f}%" if math.isfinite(float(pct)) else ""
    except (TypeError,ValueError):pct_text=""
    st.markdown(f"""<div class="sr-soxl"><div><div class="sr-soxl-label">집중 추적 · SOXL</div>
    <strong>{safe(close if close!="—" else "미확인")}</strong><small>{safe("지난 정규장 종가" if close!="—" else "종가 확인 대상일")} · {safe(q.get("regular_close_date") or "날짜 미확인")}</small></div>
    <div><small>최근 가격 · {safe({"프리마켓":"장 시작 전","애프터마켓":"장 종료 후"}.get(q.get("session"),q.get("session")) or "자료 없음")}</small><strong style="font-size:18px">{safe(current if current!="—" else "미확인")}{safe(pct_text)}</strong>
    <small>{safe(q.get("price_time_kst") or "시각 미확인")}</small></div></div>""",unsafe_allow_html=True)
render_soxl_focus(us_live)
# Keep the latest-data warning visible, but move repeated and technical details behind one touch.
if market_data_stale:
    st.markdown("**이전 자료입니다.** 최신 종가 확인 후 매수 여부를 판단하세요.")
with st.expander("시세 갱신 내역",expanded=False):
    try:live_panels.render_freshness(st,bde_live)
    except Exception:st.warning("자료 기준일을 확인할 수 없습니다.")
    st.caption("시장별 마지막 확인 날짜와 시세 조회 실패 건수를 보여줍니다.")

us_alert=us_live_quotes.night_alert(us_live.get("quotes"))
us_live_quotes.render_banner(st,us_alert)
# Existing decision, audit and screening functions remain unchanged.
elite_snapshot=elite_badge.snapshot(bde_live,bde_summary)
with st.expander("매수 후보와 선정 기준",expanded=False):
    st.markdown("**매수 후보는 어떻게 고르나요?**")
    st.caption("먼저 주가가 오르기 시작하는 다섯 가지 패턴을 찾고, 아래 기준으로 걸러냅니다.")
    st.markdown("1. **시장 위험(B)**: 주식시장이 위험한 때는 신규 매수를 보류합니다.\n"
                "2. **기업 공시(D)**: 기업의 중요한 공시를 확인합니다.\n"
                "3. **기업 실적(E)**: 실적 확인은 자료 부족 시 보류될 수 있습니다.\n"
                "4. **추가 매수 기준(S+)**: 최근 60거래일 최고가와 3% 이내, 거래량은 20일 평균의 2배 이상, 최근 5거래일 기관 순매수, RSI 50~68(주가 상승·하락 강도 지표)을 확인합니다.")
    st.caption("ETF와 해외 종목은 국내 기업 공시·실적 확인 대상이 아닙니다. 공시·실적을 확인하지 못한 경우를 통과로 표시하지 않습니다.")
    st.caption("매수: 모든 적용 기준을 통과. 관심: 후보 신호는 있으나 최종 매수 기준 미달. 기준은 그대로입니다.")
    if market_data_stale:
        st.caption("아래는 마지막으로 확인한 종가 기준 기록이며 오늘의 판단이 아닙니다.")
    if live_panels.breakdown_of(bde_live) is not None:
        try:live_panels.render_screening_breakdown(st,bde_live)
        except Exception:st.caption("종목별 선정 이유를 불러오지 못했습니다.")
    else:
        st.caption("종목별 선정 이유는 다음 정상 갱신부터 표시됩니다.")
    render_bde(st,bde_summary,bde_live)

with st.expander("미국 주식·ETF 시세",expanded=False):
    try:
        table=us_live_quotes.quote_table(us_live.get("quotes"))
        st.dataframe(table.rename(columns={"티커":"종목 코드","세션":"거래 시간대","상태":"조회 상태"}),hide_index=True,use_container_width=True)
        st.caption("QQQ·QLD·SOXL의 최근 가격과 지난 정규장 종가입니다. 등락률은 직전 정규장 종가 대비입니다. 출처: "+us_live_quotes.QUOTE_SOURCE)
        if us_live.get("error"):
            st.caption("일부 시세가 확인되지 않았습니다. 확인된 값만 표시합니다.")
        for code,_ in us_live_quotes.WATCH_TICKERS:
            note=((us_live.get("quotes") or {}).get(code) or {}).get("note")
            if note:st.caption(f"{code}: {note}")
        if us_alert.get("stale_text") and not us_alert.get("active"):
            st.caption(us_alert["stale_text"])
        st.caption(f"급락 경고: QQQ {us_live_quotes.CRASH_PCT:.1f}%, QLD {us_live_quotes.LEVERAGED_CRASH_PCT['QLD']:.1f}%, SOXL {us_live_quotes.LEVERAGED_CRASH_PCT['SOXL']:.1f}% 이하. 마지막 체결이 {us_live_quotes.FRESH_MINUTES}분보다 오래되면 경고하지 않습니다.")
    except Exception:st.caption("미국 시세를 불러오지 못했습니다.")
st.caption("투자 참고용 · 최종 투자 판단과 손익은 본인 책임입니다.")
# 옛 연구·검증 패널 7개(예측모델 개선 현황 · 실전 합격 검증표 · 독립 검증 판정 ·
# 3회 확률 연구 · 60% 목표 · 시장별 전략 비교 · 검증 승인 센터)는 2026-12-05 첫 화면 정리에서 제거했다.
# 감사 근거는 🧭 B+D+E 패널 안에 그대로 남아 있고, audit_runtime·감사 파일은 백그라운드에서 계속 돈다.
if access_mode()=="private":
    with st.sidebar:
        st.caption("로그인 계정: "+str(st.user.get("email") or "—"))
        st.button("로그아웃",on_click=st.logout,key="logout")

@st.cache_data(ttl=86400,show_spinner=False)
def universe():return get_universe()

@st.cache_data(ttl=3600,show_spinner=False)
def strategy_status():
    p=Path("data/strategy-lab-latest.json")
    if not p.exists():return {}
    try:return json.loads(p.read_text(encoding="utf-8")).get("markets",{})
    except Exception:return {}

@st.cache_data(ttl=21600,show_spinner=False)
def priced(code,market):
    d,source=get_prices(code,market)
    return compute(d),source

@st.cache_data(ttl=10800,show_spinner=False)
def flows(code,date):return get_flows(code,date)

@st.cache_data(ttl=21600,show_spinner=False)
def quote_check(code,market,date,close,source):
    return verify_recent_close(code,market,date,close,source)

@st.cache_data(ttl=21600,show_spinner=False)
def us_index_row():
    """나스닥100 연구 기준의 지수 국면(QQQ). 실패하면 빈 dict로 두고 판정을 잠근다."""
    try:return us_research_badge.latest_index_row()
    except Exception:return {}

try: listing=universe()
except Exception as e:
    st.error(f"종목 목록 초기화 실패: {e}")
    st.stop()

def analyze_item(item,with_flow=True):
    code,name,market,sector=item
    data,src=priced(code,market)
    flow_data=None
    flow_error=None
    if market in ("KR","KQ") and with_flow:
        try:
            flow_data=flows(code,str(data.index[-1].date()))
        except Exception as exc:
            flow_error=str(exc)[:160]
    r=evaluate(data,market=market,flow=flow_data)
    qc=quote_check(code,market,str(data.index[-1].date()),float(data.Close.iloc[-1]),src)
    r["quote_check"]=qc
    # 0.5% 경고 / 2% 유보 2단계 정책을 quote_gate 한 곳에서 적용한다.
    # 2% 초과 불일치·미검증이면 '연구용 매수 후보·실거래 미승인'까지 포함한 모든 매수 후보를
    # 보류 신호로 내려 🟢 매수 배지(연구 배지 포함)와 today_signals 연계를 막는다.
    quote_gate.apply_to_result(r,qc)
    return data,src,r,flow_data,flow_error

def to_row(item,with_flow=True,market_rank=None):
    code,name,market,sector=item
    data,src,r,flow_data,flow_error=analyze_item(item,with_flow=with_flow)
    f=flow_data or {}
    foreign=f.get("외국인",{})
    institution=f.get("기관",{})
    try:
        ideas=playbook(data,market,capital=(10_000_000.0 if market in ("KR","KQ") else 100_000.0))["setups"]
    except Exception:
        ideas=[]
    us_info=us_research_badge.classify(data,us_index_row(),code) if market=="US" else None
    research_market=strategy_status().get(market,{})
    qualifying_ideas=[z for z in ideas
       if research_market.get("research_eligible") and
          z["strategy"]==research_market.get("selected_for_diagnostic")]
    best_idea=max(ideas,key=lambda z:z["target_upside_pct"]) if ideas else None
    labels={"trend_breakout":"고점 돌파","trend_pullback":"눌림목 반등","momentum_reentry":"MACD 재상승"}
    return {
      "분석 상태":("가격 교차검증 경고" if r["quote_check"].get("status")=="mismatch" else "가격 교차검증 미완료" if r["quote_check"].get("status")!="agree" else "보조시세 일치"),
      "목표가 산정 상태":("10거래일 경로 기반" if r.get("trade_target") is not None else "산정 불가·기술 저항선 별도 참고"),
      "목표가 미산정 사유":("" if r.get("trade_target") is not None else r.get("trade_plan_basis","근거 부족")),
      "구분":(f"코스피 {market_rank}위" if market_rank is not None else "국내 ETF") if market=="KR" else (f"코스닥 {market_rank}위" if market_rank is not None else "코스닥") if market=="KQ" else (f"나스닥 {market_rank}위" if market_rank is not None else "미국 ETF"),
      "종목":name,"코드":code,"업종":sector,
      "거래일":r["date"],"통화":"KRW" if market in ("KR","KQ") else "USD",
      "종가":round(r["price"],2),"전일대비 %":round(r["change"],2),
      "점수":r["score"],"점수 기준":r["score_basis"],"기술점수":r["technical_score"],"기술만점":r["technical_max"],
      "매매 판단":r["signal"],
      "나스닥100 연구 상태":us_info["state"] if us_info else "",
      "나스닥100 연구 판정":us_info["label"] if us_info else "",
      "전략 진입 조건":" / ".join(labels.get(z["strategy"],z["strategy"]) for z in ideas) if ideas else "해당 없음",
      "전략 검증 통과 후보":("예·실전 승인 아님" if qualifying_ideas else "아니오"),
      "전략 연구 목표상승 %":best_idea["target_upside_pct"] if best_idea else None,
      "전략 연구 손절폭 %":best_idea["stop_risk_pct"] if best_idea else None,
      "시장 위험국면":r.get("risk_regime","미확인"),
      "실전 전략 승인":"미승인" if not r.get("live_strategy_approved") else "승인",
      "기술 판단(목표 검증 전)":r["technical_signal_before_gate"],
      "목표 상승여력 %":round(r["upside_pct"],2) if r["upside_pct"] is not None else None,
      "기대손익비(R)":round(r["entry_rr"],2) if r["entry_rr"] is not None else None,
      "매매 판단 근거":r["entry_reason"],
      "중장기 상승추세":("확인" if r["medium_long_trend_rising"] else "미확인"),
      "외국인 5일 순매수(주)":foreign.get("5일"),"외국인 20일 순매수(주)":foreign.get("20일"),
      "기관 5일 순매수(주)":institution.get("5일"),"기관 20일 순매수(주)":institution.get("20일"),
      "RSI":round(r["rsi"],1) if r["rsi"] is not None else None,
      "RSI 5일 변화":round(r["rsi_delta5"],1) if r["rsi_delta5"] is not None else None,
      "ADX":round(r["adx"],1) if r["adx"] is not None else None,
      "20일선":round(r["ma20"],2) if r["ma20"] is not None else None,
      "60일선":round(r["ma60"],2) if r["ma60"] is not None else None,
      "120일선":round(r["ma120"],2) if r["ma120"] is not None else None,
      "200일선":round(r["ma200"],2) if r["ma200"] is not None else None,
      "거래량/20일 평균":round(r["volratio"],2) if r["volratio"] is not None else None,
      "OBV":"매수 우세" if r["obv_up"] else "우세 아님" if r["volume_available"] else "자료 없음",
      "1년 최고가":round(r["hi52"],2) if r["hi52"] else None,
      "1년 최저가":round(r["lo52"],2) if r["lo52"] else None,
      "손절 참고":round(r["stop"],2) if r["stop"] is not None else None,
      "손절폭 %":round(r["stop_risk_pct"],2) if r["stop_risk_pct"] is not None else None,
      "통합 목표가":round(r["trade_target"],2) if r["trade_target"] is not None else None,
      "2차 익절 참고":round(r["trade_target2"],2) if r["trade_target2"] is not None else None,
      "과거 저항 참고":round(r["integrated_target"],2) if r["integrated_target"] is not None else None,
      "과거 전체 표본":r["historical_samples"],"학습 표본":r.get("historical_calibration_samples",0),"독립 평가 표본":r.get("historical_evaluation_samples",0),
      "과거 비용 반영 손익 %":r["historical_net_expectancy_pct"],
      "선택 익절 기준":r["historical_target_choice"],
      "과거 1차 익절 우선 %":r["historical_target_first_pct"],
      "과거 2차 익절 우선 %":r["historical_second_first_pct"],
      "과거 손절 우선 %":r["historical_stop_first_pct"],
      "익절 산정 근거":r["trade_plan_basis"],
      "목표 여건":r["target_grade"],
      "목표 분석점수":r["target_signal_points"],
      "목표 수급반영":r["target_inputs"],
      "거래량 돌파":("확인" if r["resistance_breakout"] else "미확인") if r["resistance_breakout"] is not None else "자료 부족",
      "1차 저항 목표":round(r["target1"],2) if r["target1"] is not None else None,
      "2차 저항 목표":round(r["target2"],2) if r["target2"] is not None else None,
      "2R 손익비 목표":round(r["target"],2) if r["target"] is not None else None,
      "1차 저항 근거":r["target1_basis"],
      "2차 저항 근거":r["target2_basis"],
      "1차 기대손익비(R)":round(r["target1_r"],2) if r["target1_r"] is not None else None,
      "2차 기대손익비(R)":round(r["target2_r"],2) if r["target2_r"] is not None else None,
      "통합목표 손익비(R)":round(r["target_r"],2) if r["target_r"] is not None else None,
      "목표 판단 근거":r["target_evidence"],
      "매물대 분석":r["volume_profile"],
      "시세 출처":src,
      "종가 교차검증":quote_gate.label(r["quote_check"]),
      "종가 차이 %":r["quote_check"]["difference_pct"],
      "교차검증 설명":r["quote_check"]["reason"]}

def fmt(v,market="KR"):
    return "—" if v is None else (f"{v:,.2f}" if market=="US" else f"{v:,.0f}")

with st.sidebar:
    st.header("조회 설정")
    st.caption("코스피 · 코스닥 · 나스닥100 + ETF 3종 · 종가 기준")
    if st.button("🔄 종목·시세 갱신",use_container_width=True):
        st.cache_data.clear()
        for k in list(st.session_state):
            if k.startswith("results_"):st.session_state.pop(k,None)
        st.rerun()
    with_flow=st.checkbox("외국인·기관 수급 포함 (느릴 수 있음)",value=True)
    # 긴 설명은 화면에서 접어 둔다(필요할 때만 펼침).
    with st.expander("상세 안내",expanded=False):
        st.caption("수급 조회가 실패하면 기술점수(80점 만점)를 100점으로 환산해 표시합니다. "
                   "점수 기준 열에서 기술환산과 종합을 구분합니다.")
        st.caption("국내 수급 출처: K-Export Stars의 KIS 기반 파생 집계, CC BY 4.0 "
                   "(기준일·조회 결과 확인 후 반영).")
        st.caption("자동매매 없음 · 점수는 사전 검증되지 않은 참고 규칙입니다.")

MARKET_LABELS={"KR":"🇰🇷 코스피 100 + TIGER ETF","KQ":"🇰🇷 코스닥 100","US":"🇺🇸 나스닥100 + SOXL"}
active=st.segmented_control("분석할 시장 선택",options=list(MARKET_LABELS),
    default="KR",format_func=lambda key:MARKET_LABELS[key],
    selection_mode="single",key="active_market")
if active is None:active="KR"
if active=="US":
    st.caption("나스닥100의 🟢 매수(연구)는 전용 연구 기준(기대 승률 55% 안팎)이며 코스피·코스닥 기준과 다릅니다.")
entries=listing[active]
if listing["KR_error"]:
    st.warning("코스피 시총 상위 100종목 목록을 조회하지 못했습니다. 필수 ETF 2개만 표시합니다. 임의 종목을 100개로 채우지 않습니다. 오류: "+listing["KR_error"][:230])

if listing["KQ_error"]:
    st.warning("코스닥 시총 상위 100종목 목록을 조회하지 못했습니다. 임의의 종목으로 채우지 않습니다. 오류: "+listing["KQ_error"][:230])

ranking_tab,candidate_tab,detail_tab,flow_tab,guide_tab,theme_tab,ledger_tab=st.tabs(["📋 선택 시장 분석","🔎 투자 후보 탐색","📊 상세 차트","🏦 국내 수급","ℹ️ 분석 기준","🔥 테마·급등 레이더","📒 실전 신호 기록부"])

def ranking_page(mkt):
    items=listing[mkt]
    if not items:
        st.error("현재 종목 목록을 조회할 수 없습니다.")
        return
    st.subheader("코스피 시총 100 + TIGER ETF 2종" if mkt=="KR" else "코스닥 시총 상위 100" if mkt=="KQ" else "Nasdaq-100 기업 100 + SOXL")
    st.caption(f"{len(items)}종목 · 50종목씩 분석 · 가격이력 250봉 미만 종목은 제외")
    mandatories={"472150","0262B0"} if mkt=="KR" else {"SOXL"} if mkt=="US" else set()
    # The universe is pre-ranked by exchange market cap. Keep this stable order.
    ordered=[t for t in items if t[0] in mandatories]+[t for t in items if t[0] not in mandatories]
    order_index={code:i for i,(code,_,_,_) in enumerate(ordered)}
    market_rank={code:i for i,(code,_,_,_) in enumerate(
        (t for t in ordered if t[0] not in mandatories),start=1)}
    if mkt=="US" and not listing.get("US_cap_sorted",False):
        st.warning("나스닥 시가총액 자료 조회가 실패하여 현재 표시 순서는 정확한 시총순이 아닙니다. 시총 확인 시에만 시총순으로 표시합니다.")
    if mkt in ("KR","KQ"):
        unknown=sum(t[3]=="업종 확인 불가" for t in ordered)
        if unknown:
            st.warning(f"업종 조회 실패 {unknown}개: 국내 구성 출처·조회 오류를 확인하세요.")
    key="results_v26_"+mkt+("_flow" if with_flow else "_tech")
    if key not in st.session_state:
        st.session_state[key]={"rows":{},"errors":{},"batches":[]}
    state=st.session_state[key]
    page_key="result_batch_page_v26_"+mkt+("_flow" if with_flow else "_tech")
    left,right=st.columns([3,1])
    remaining=[t for t in ordered if t[0] not in state["rows"] and t[0] not in state["errors"]]
    if left.button("▶ 다음 50종목 실제 시세 분석",key="run"+mkt,type="primary",
                   disabled=not remaining):
        batch=remaining[:50]
        # Record each attempted ticker by batch even if a data provider fails.
        # This prevents failures from shifting the following 50 onto the first page.
        state["batches"].append([item[0] for item in batch])
        st.session_state[page_key]=len(state["batches"])
        progress=st.progress(0,text=f"새 분석 0/{len(batch)}")
        for idx,item in enumerate(batch,1):
            try:
                state["rows"][item[0]]=to_row(item,with_flow=with_flow,market_rank=market_rank.get(item[0]))
            except Exception as e:
                state["errors"][item[0]]={"종목":item[1],"코드":item[0],"오류":str(e)[:260]}
            progress.progress(idx/len(batch),text=f"새 분석 {idx}/{len(batch)} — {item[1]}")
        progress.empty()
    if right.button("이 시장 결과 초기화",key="reset"+mkt):
        st.session_state[key]={"rows":{},"errors":{},"batches":[]}
        st.session_state.pop(page_key,None)
        st.rerun()
    if state["errors"] and st.button(f"↻ 조회 실패 {len(state['errors'])}개만 재시도",key="retry_"+mkt):
        lookup={t[0]:t for t in ordered}
        failed_codes=list(state["errors"])
        progress=st.progress(0,text="오류 종목 재조회")
        for idx,code in enumerate(failed_codes,1):
            if code in lookup:
                try:
                    state["rows"][code]=to_row(lookup[code],with_flow=with_flow,market_rank=market_rank.get(code))
                    state["errors"].pop(code,None)
                except Exception as e:
                    state["errors"][code]["오류"]=str(e)[:260]
            progress.progress(idx/len(failed_codes),text=f"오류 재시도 {idx}/{len(failed_codes)}")
        progress.empty()
    success=len(state["rows"]); fail=len(state["errors"])
    # 🔥 테마·급등 레이더 교차 표시(표시 전용): 기존 🟢 매수·🟡 관심 판정과 급등 A/B에
    # 동시에 걸린 종목은 두 화면 모두에 '🟢 매수 + 🔥 급등 A안'처럼 함께 보여 준다.
    try:buy_badges=theme_radar_panel.buy_badge_lookup(list(state["rows"].values()),elite_snapshot,mkt,live=bde_live)
    except Exception:buy_badges={}
    try:radar_map=theme_radar_panel.radar_bands(theme_radar_panel.current_live_payload(st))
    except Exception:radar_map={}
    if success or fail:  # 분석 전에는 빈 진행 바를 띄우지 않는다.
        st.progress((success+fail)/len(ordered),text=f"분석 진행: {success+fail}/{len(ordered)} (정상 {success} · 오류 {fail})")
    if success:
        checked=list(state["rows"].values())
        disagreement=sum(x.get("종가 교차검증")=="종가 차이 큼·매수 보류" for x in checked)
        not_verified=sum(x.get("종가 교차검증")=="교차검증 불가" for x in checked)
        if disagreement or not_verified:
            st.caption(f"보조 시세 검토: 큰 차이(2% 초과) {disagreement}개 · 교차검증 불가 {not_verified}개. "
                       "작은 공급처 차이보다 상승여력·손절폭·손익비를 우선해서 비교하세요.")
        approved=sum(x.get("매매 판단") in ("매수 검토","강한 매수 검토") for x in checked)
        technical_only=sum(x.get("매매 판단") in ("연구용 매수 후보·실거래 미승인","연구용 후보·위험조건 미충족") for x in checked)
        gated=sum("매수 유보" in str(x.get("매매 판단","")) and
                  str(x.get("기술 판단(목표 검증 전)","")).startswith(("매수 검토","강한 매수 검토","기술매수 후보"))
                  for x in checked)
        elite_passed=elite_badge.passed_count(elite_snapshot,mkt,[x.get("코드") for x in checked])
        st.caption(f"분석 완료 기준 1차 예선 매수 신호: 수급 확인 {approved}개 · 기술매수 후보(수급 미확인) {technical_only}개 "
                   f"· 목표가·손익비로 유보 {gated}개 · 기타 {success-approved-technical_only-gated}개")
        if mkt=="US":
            us_passed=sum(1 for x in checked if x.get(us_research_badge.STATE_COLUMN)==us_research_badge.PASSED)
            us_nobase=sum(1 for x in checked if x.get(us_research_badge.STATE_COLUMN)==us_research_badge.NO_BASELINE)
            st.caption(f"이 중 나스닥100 연구 기준 통과 {us_passed}개 · 표본 부족 {us_nobase}개 — 🟢 매수(연구)는 연구 기준을 통과한 종목에만 표시합니다(기대 승률 55% 안팎).")
            # 연구 기준을 통과한 소수 종목만 야간·장외 가격으로 다시 계산한다(가벼운 조회·최대 12종목).
            try:
                live_codes=[x.get("코드") for x in checked
                            if x.get(us_research_badge.STATE_COLUMN)==us_research_badge.PASSED]
                live_codes=[c for c in live_codes if c and c not in us_research_badge.NO_BASELINE_TICKERS]
                # 통과 종목이 적으면 점수 상위 미통과 종목까지 채워, 야간 가격으로 조건이 바뀌는지 본다(최대 12).
                room=max(0,us_live_quotes.MAX_RESEARCH_CODES-len(live_codes))
                if room:
                    near=sorted([x for x in checked
                                 if x.get(us_research_badge.STATE_COLUMN)==us_research_badge.FAILED
                                 and x.get("코드") not in live_codes],
                                key=lambda x:(float(x.get("점수")) if isinstance(x.get("점수"),(int,float)) else 0.0),
                                reverse=True)[:room]
                    live_codes+= [x.get("코드") for x in near if x.get("코드")]
                if live_codes:
                    live_snap=us_quotes_for(tuple(live_codes+["QQQ"]))
                    live_stocks={}
                    for code in live_codes:
                        try:live_stocks[code]=priced(code,"US")[0]
                        except Exception:live_stocks[code]=None
                    live_idx=us_live_quotes.live_index_row((live_snap.get("quotes") or {}).get("QQQ"))
                    live_rows=us_live_quotes.research_rows(live_codes,stocks=live_stocks,
                                                           quotes=live_snap.get("quotes"),idx_row=live_idx)
                    note=("실시간 시세 조회 실패 — 확정 일봉 기준만 유효합니다." if live_snap.get("error") else
                          ("기준 시각 "+str(live_snap.get("as_of_kst"))+" KST · QQQ 야간 재계산 반영 · 대상 "+str(len(live_codes))+"종목(통과 우선)"
                           if live_snap.get("as_of_kst") else
                           "야간 체결이 없어 직전 정규장 종가로 다시 계산했습니다."))
                    us_live_quotes.render_research_live(st,live_rows,note=note)
                else:
                    st.caption("🕒 나스닥100 연구 기준 실시간 재계산 — 이번 묶음에 다시 계산할 종목이 없습니다.")
            except Exception as exc:
                st.caption(f"🕒 나스닥100 연구 실시간 재계산을 건너뛰었습니다({type(exc).__name__}).")
        else:
            st.caption(f"이 중 B+D+E + S+ 4조건 통과 {elite_passed}개 — 🟢 매수는 B+D+E와 S+ 4조건을 모두 통과한 종목에만 표시합니다.")
        if approved==0:
            st.info("1차 예선 매수 신호 0개는 매수할 주식이 없다는 뜻이 아닙니다. "
                    "수급 미확인 시에는 기술적 매수 후보로 분류하고, 과거 10거래일 경로·손절 위험으로 추가 유보될 수 있습니다. "
                    "기술 판단(목표 검증 전) 열과 매매 판단 근거를 확인하세요. 백테스트 검증 전 참고 신호입니다.")
    if success:
        df=pd.DataFrame(list(state["rows"].values()))
        df["_market_order"]=df["코드"].map(order_index)
        df=df.sort_values("_market_order",ascending=True).drop(columns="_market_order")
        # Display the exact batch that was just analyzed, not the first 50
        # successful rows. The next-analysis button automatically selects it.
        pages=len(state["batches"])
        if pages==0:
            # Graceful fallback for an old/stale Streamlit session.
            state["batches"]=[list(state["rows"])+list(state["errors"])]
            pages=1
        if st.session_state.get(page_key) not in range(1,pages+1):
            st.session_state[page_key]=pages
        page=st.selectbox("분석 결과 묶음 (최대 50개씩)",
                          list(range(1,pages+1)),key=page_key,
                          format_func=lambda p:f"{p}번째 50종목 / 총 {pages}묶음")
        # Prioritize actionable prices and the trading decision in the horizontal table.
        primary_cols=("구분","종목","코드","업종","거래일","통화","분석 상태","목표가 산정 상태",
                      "매매 판단","종가","통합 목표가","손절 참고","중장기 상승추세",
                      "목표 상승여력 %","손절폭 %","기대손익비(R)","과거 비용 반영 손익 %",
                      "2차 익절 참고","과거 저항 참고","목표가 미산정 사유","1년 최고가","1년 최저가")
        first=[col for col in primary_cols if col in df.columns]
        df=df[first+[col for col in df.columns if col not in first]]
        batch_codes=set(state["batches"][page-1])
        shown=df[df["코드"].isin(batch_codes)]
        batch_failed=sum(code in state["errors"] for code in batch_codes)
        st.caption(f"{page}번째 분석 묶음: 정상 {len(shown)}개 · 조회 실패 {batch_failed}개 "
                   f"| 누적 정상 {len(df)}개 · 누적 분석 {success+fail}/{len(ordered)}개")
        # Display thousands separators for every price/target/MA field,
        # without converting stored numeric values or changing CSV data.
        price_cols=("종가","20일선","60일선","120일선","200일선",
                    "1년 최고가","1년 최저가","손절 참고","통합 목표가","2차 익절 참고","과거 저항 참고",
                    "1차 저항 목표","2차 저항 목표","2R 손익비 목표")
        number_formats={col:("{:,.2f}" if mkt=="US" else "{:,.0f}") for col in price_cols if col in shown.columns}
        for col in ("점수","기술점수","기술만점","목표 분석점수"):
            if col in shown.columns:
                number_formats[col]="{:.0f}"
        # Net-buy figures are share counts: group thousands, no fractional shares.
        for col in ("외국인 5일 순매수(주)","외국인 20일 순매수(주)",
                    "기관 5일 순매수(주)","기관 20일 순매수(주)"):
            if col in shown.columns:
                number_formats[col]="{:,.0f}"
        # Keep meaningful indicator precision, hide insignificant trailing zeros.
        for col in ("RSI","RSI 5일 변화","ADX"):
            if col in shown.columns:
                number_formats[col]=lambda v: f"{v:.1f}".rstrip("0").rstrip(".")
        for col in ("거래량/20일 평균","1차 기대손익비(R)",
                    "2차 기대손익비(R)","통합목표 손익비(R)","기대손익비(R)"):
            if col in shown.columns:
                number_formats[col]=lambda v: f"{v:.2f}".rstrip("0").rstrip(".")
        if "전일대비 %" in shown.columns:
            number_formats["전일대비 %"]="{:.2f}"
        if "목표 상승여력 %" in shown.columns:
            number_formats["목표 상승여력 %"]="{:.2f}"
        if "손절폭 %" in shown.columns:
            number_formats["손절폭 %"]="{:.2f}"
        if "과거 비용 반영 손익 %" in shown.columns:
            number_formats["과거 비용 반영 손익 %"]="{:+.2f}"
        for col in ("과거 1차 익절 우선 %","과거 2차 익절 우선 %",
                    "과거 손절 우선 %"):
            if col in shown.columns:number_formats[col]="{:.1f}"
        if "과거 경로 표본" in shown.columns:number_formats["과거 경로 표본"]="{:,.0f}"
        if "종가 차이 %" in shown.columns:
            number_formats["종가 차이 %"]="{:.2f}"
        missing_targets=int(shown["통합 목표가"].isna().sum()) if "통합 목표가" in shown else 0
        if missing_targets:
            st.info(f"현재 묶음 {missing_targets}개 종목은 과거 경로 부족 또는 상승 목표가 미성립으로 목표가를 산정하지 않았습니다. 저항선은 별도 참고치입니다.")
        # 화면 다이어트: 기본 표는 핵심 열만 보여 가로 스크롤 없이 한눈에 보이게 한다(1년 최고가·최저가 포함).
        # 계산·CSV 저장은 아래 전체 열(df)을 그대로 유지한다.
        # 매매 판단은 4단계 컬러 배지로 보여 주고, 원문 신호는 바로 뒤 상세 열과 CSV에 남긴다.
        # 🟢 매수는 1차 예선과 B+D+E·S+ 정예 4조건을 모두 통과한 종목에만 남긴다. 못 넘은 매수는 🟡 관심으로 내린다.
        raw_badge_view=signal_badge.badge_frame(shown)
        gated_view=elite_badge.judge(raw_badge_view,elite_snapshot,mkt)
        stage_counts=signal_badge.stage_counts(gated_view["매매 판단"])
        stage_pick=st.selectbox(
            "신호 단계 필터",list(signal_badge.FILTER_OPTIONS),
            key="stage_filter_"+mkt+("_flow" if with_flow else "_tech"),
            format_func=lambda s:s if s=="전체" else f"{s} ({stage_counts.get(s,0)}개)")
        badge_view=signal_badge.filter_stage(gated_view,stage_pick)
        # 🔥 급등 A/B와 겹치는 종목은 표에 '교차 신호' 열로 '🟢 매수 + 🔥 급등 A안'을 함께 남긴다.
        overlap_labels=theme_radar_panel.buy_table_overlap_labels(badge_view,radar_map)
        overlap_hits=sum(1 for label in overlap_labels if label!=theme_radar_panel.NO_OVERLAP)
        if overlap_hits:
            badge_view=badge_view.copy()
            badge_view[theme_radar_panel.OVERLAP_COLUMN]=overlap_labels
        core_cols,detail_cols=core_detail_columns(list(badge_view.columns))
        if overlap_hits:
            detail_cols=[c for c in detail_cols if c!=theme_radar_panel.OVERLAP_COLUMN]
            _pos=core_cols.index("매매 판단")+1 if "매매 판단" in core_cols else 0
            core_cols=core_cols[:_pos]+[theme_radar_panel.OVERLAP_COLUMN]+core_cols[_pos:]
        detail_cols=signal_badge.detail_first(detail_cols)
        show_details=st.checkbox(
            f"🔧 상세 진단 열 {len(detail_cols)}개 펼쳐 보기 (20~200일선·RSI·매물대·표본 수·산정 근거 등)",
            value=False,key="detail_cols_"+mkt+("_flow" if with_flow else "_tech"))
        display_cols=core_cols+detail_cols if show_details else core_cols
        st.caption(f"표시 열 {len(display_cols)}개 · CSV는 전체 열 · "
                   f"1차 예선만 통과해 🟡 관심으로 내린 종목 {elite_badge.regressed_count(raw_badge_view,gated_view)}개")
        # 배지·매수 기준 설명은 길어서 표 위에 늘어놓지 않고 한 겹 접는다(판정 기준은 그대로).
        with st.expander("🟢 매수 기준 · 배지 설명",expanded=False):
            st.caption(elite_badge.rule_text(elite_snapshot,mkt))
            if mkt=="US":
                st.caption(us_research_badge.summary_line(gated_view.get(us_research_badge.STATE_COLUMN,[])))
                st.caption(us_research_badge.no_baseline_text("US"))
            else:
                st.caption(us_research_badge.no_baseline_text("KR"))
            st.caption("매매 판단은 4단계 배지(🟢 매수 · 🟡 관심 · ⚪ 관망 · 🔴 매도)로 표시합니다. "
                       "사유는 'B+D+E+S+ 판정'·'매매 판단 상세' 열(상세 펼침)과 CSV에 적었습니다.")
            st.caption(f"표시 열 {len(display_cols)}개 — "+
                       (f"핵심 {len(core_cols)}개 + 상세 {len(detail_cols)}개(가로 스크롤 필요)" if show_details else
                        f"핵심 {len(core_cols)}개만 표시 · 상세 {len(detail_cols)}개는 접힘"))
        if badge_view.empty:
            st.info(f"{stage_pick} 신호에 해당하는 종목이 이 묶음에 없습니다. 필터를 '전체'로 바꾸면 전체 분석 결과를 볼 수 있습니다.")
        shown_fmt={col:f for col,f in number_formats.items() if col in display_cols}
        view,finished=display_frame(badge_view[display_cols],shown_fmt)
        styled=view.style.format({c:f for c,f in shown_fmt.items() if c not in finished},na_rep="—")
        right_cols=[c for c in finished if c in view.columns]
        if right_cols:
            styled=styled.set_properties(subset=right_cols,**{"text-align":"right"})
        styled=signal_badge.style_badges(styled,view,dark=dark_theme())
        if not badge_view.empty:
            st.dataframe(styled,hide_index=True,use_container_width=True,
                         height=max(260,min(510,60+len(badge_view)*26)) if show_details else max(220,min(420,60+len(badge_view)*22)))
        # CSV는 원신호를 그대로 두고 정예 판정 열을 덧붙인다(표와 같은 기준, 파일로 받아도 오해 없게).
        csv_view=elite_badge.annotate(df,elite_snapshot,mkt)
        st.download_button("📥 분석 결과 CSV 저장",csv_view.fillna("—").to_csv(index=False).encode("utf-8-sig"),f"STOCK_RADAR200_{mkt}.csv","text/csv",key="csv"+mkt)
    else:
        st.info("▶ 버튼을 누르면 50종목씩 실제 시세로 분석합니다.")
    if fail:
        with st.expander(f"⚠️ 조회 실패 {fail}개 — 원인 확인",expanded=False):
            st.dataframe(pd.DataFrame(list(state["errors"].values())),hide_index=True,use_container_width=True)
    with st.expander(f"전체 구성 종목 {len(ordered)}개 보기 (50개씩)",expanded=False):
        if mandatories:
            st.caption(f"고정 포함: "+", ".join(t[1] for t in ordered if t[0] in mandatories))
        if mkt in ("KR","KQ"):
            st.caption("구분의 코스피/코스닥 N위는 해당 시장 일반주 시총 순위이며 ETF는 순위에서 제외합니다.")
        listing_pages=max(1,(len(ordered)+49)//50)
        listing_page=st.selectbox("종목 목록 페이지",list(range(1,listing_pages+1)),key="listing_page_"+mkt,
                                   format_func=lambda p:f"{p}페이지 / {listing_pages}페이지")
        page_items=ordered[(listing_page-1)*50:listing_page*50]
        st.dataframe(pd.DataFrame([{"구분":(f"코스피 {market_rank[c]}위" if mkt=="KR" else f"코스닥 {market_rank[c]}위" if mkt=="KQ" else f"나스닥 {market_rank[c]}위") if c in market_rank else ("국내 ETF" if mkt=="KR" else "미국 ETF"),"코드":c,"종목":n,"업종":s} for c,n,_,s in page_items]),use_container_width=True,hide_index=True,height=360)
    # 레이더 자체 설명과 교차 신호 안내는 패널에서 한 번만 표시한다.
    try:theme_radar_panel.render(st,key_prefix="buy_tab_",buy_badges=buy_badges)
    except Exception as exc:st.error(f"테마·급등 레이더 화면을 그리지 못했습니다({type(exc).__name__}).")

with ranking_tab:ranking_page(active)

with candidate_tab:
    st.subheader("투자 후보 탐색 — "+MARKET_LABELS[active])
    st.caption("실제 분석된 종목만 표시합니다. 기술 상승 신호·수급·종가 검증을 별도로 구분해 비교합니다.")
    result_key="results_v26_"+active+("_flow" if with_flow else "_tech")
    result_state=st.session_state.get(result_key,{"rows":{}})
    if not result_state.get("rows"):
        st.info("선택 시장 분석 탭에서 먼저 50종목 실제 분석을 실행하세요.")
    else:
        candidates=pd.DataFrame(list(result_state["rows"].values()))
        st.caption(f'현재 분석 자료 {len(candidates)}개 — 전체 {len(listing[active])}개 종목 중 조회된 결과')
        groups={
            "전체":"전체",
            "연구용 후보(경고 포함)":"연구용 후보(경고 포함)",
            "기술적 상승 신호":"기술적 상승 신호",
            "전략 진입 조건 충족":"전략 진입 조건 충족",
            "종가 확인 필요":"종가 확인 필요",
            "매수 유보·관찰":"매수 유보·관찰"}
        filter_choice=st.selectbox("후보 필터",list(groups),key="candidate_filter_"+active)
        if filter_choice=="연구용 후보(경고 포함)":
            candidates=candidates[candidates["매매 판단"].isin(("연구용 매수 후보·실거래 미승인","연구용 후보·위험조건 미충족"))]
        elif filter_choice=="전략 진입 조건 충족":
            candidates=candidates[candidates["전략 검증 통과 후보"]=="예·실전 승인 아님"]
        elif filter_choice=="기술적 상승 신호":
            candidates=candidates[candidates["기술 판단(목표 검증 전)"].isin(
                ("매수 검토","강한 매수 검토","기술매수 후보·수급 미확인"))]
        elif filter_choice=="종가 확인 필요":
            candidates=candidates[candidates["종가 교차검증"]!="보조 시세 일치(공식값 미검증)"]
        elif filter_choice=="매수 유보·관찰":
            candidates=candidates[~candidates["매매 판단"].isin(("연구용 매수 후보·실거래 미승인","연구용 후보·위험조건 미충족"))]
        sort_col=st.selectbox("정렬 기준",["점수","목표 상승여력 %","기대손익비(R)","전략 연구 목표상승 %"],
                              key="candidate_sort_"+active)
        candidates=candidates.sort_values(sort_col,ascending=False,na_position="last")
        columns=["구분","종목","코드","전략 검증 통과 후보","전략 진입 조건","전략 연구 목표상승 %","전략 연구 손절폭 %","매매 판단",
                 "나스닥100 연구 상태","나스닥100 연구 판정","기술 판단(목표 검증 전)",
                 "시장 위험국면","실전 전략 승인","종가","1년 최고가","1년 최저가","전일대비 %","통합 목표가","손절 참고","목표 상승여력 %","손절폭 %",
                 "기대손익비(R)","과거 비용 반영 손익 %",
                 "과거 1차 익절 우선 %","과거 전체 표본","학습 표본","독립 평가 표본",
                 "점수","종가 교차검증","매매 판단 근거","거래일"]
        columns=[col for col in columns if col in candidates]
        st.caption(f"조건에 해당하는 종목 {len(candidates)}개")
        if len(candidates):
            fmt_cols={col:("{:,.2f}" if active=="US" and col!="점수" else "{:,.0f}") for col in ("종가","1년 최고가","1년 최저가","통합 목표가","손절 참고","점수") if col in columns}
            fmt_cols.update({col:"{:.2f}" for col in ("전일대비 %","목표 상승여력 %","손절폭 %","기대손익비(R)","과거 1차 익절 우선 %","과거 비용 반영 손익 %","전략 연구 목표상승 %","전략 연구 손절폭 %") if col in columns})
            # 결과표와 같은 원칙: 핵심 열만 보이고, 진단 열은 필요할 때만 펼친다.
            # 매매 판단은 4단계 배지로, 원문 신호는 바로 뒤 상세 열과 CSV에 남긴다.
            raw_badge_view=signal_badge.badge_frame(candidates[columns])
            badge_view=elite_badge.judge(raw_badge_view,elite_snapshot,active)
            with st.expander("🟢 매수 기준 설명",expanded=False):
                st.caption(elite_badge.rule_text(elite_snapshot,active))
                if active=="US":
                    st.caption(us_research_badge.summary_line(badge_view.get(us_research_badge.STATE_COLUMN,[])))
            core_cols,detail_cols=core_detail_columns(list(badge_view.columns))
            detail_cols=signal_badge.detail_first(detail_cols)
            show_details=st.checkbox(
                f"🔧 후보 상세 열 {len(detail_cols)}개 펼쳐 보기 "
                "(전략 진입 조건·시장 위험국면·표본 수·판단 근거 등)",
                value=False,key="candidate_detail_cols_"+active)
            display_cols=core_cols+detail_cols if show_details else core_cols
            view,finished=display_frame(badge_view[display_cols],fmt_cols)
            styled=view.style.format({c:f for c,f in fmt_cols.items()
                                      if c in display_cols and c not in finished},na_rep="—")
            right_cols=[c for c in finished if c in view.columns]
            if right_cols:
                styled=styled.set_properties(subset=right_cols,**{"text-align":"right"})
            styled=signal_badge.style_badges(styled,view,dark=dark_theme())
            st.dataframe(styled,
                         hide_index=True,use_container_width=True,
                         height=max(260,min(520,80+len(candidates)*26)) if show_details else max(220,min(420,80+len(candidates)*22)))
            st.download_button("📥 조건별 후보 CSV",candidates.to_csv(index=False).encode("utf-8-sig"),
                               f"STOCK_RADAR_candidates_{active}.csv","text/csv",key="candidate_csv_"+active)
        else:
            st.info("선택 조건에 해당하는 후보가 없습니다. 기술 신호나 종가 검증 상태를 확인하세요.")

with detail_tab:
    st.subheader("종목별 기술적 분석")
    current=listing[active]
    options={f'{name} ({code})':(code,name,m) for code,name,m,_ in current}
    if options:
        selected=st.selectbox("종목 검색 · 선택",list(options),key="detail_select_"+active)
        code,name,mkt=options[selected]
        if st.button("📈 차트 및 매매 판단 조회",key="getchart",type="primary"):
            st.session_state["detail_ticker_"+active]=selected
        if st.session_state.get("detail_ticker_"+active)==selected:
            try:
                data,src,r,flow_data,flow_error=analyze_item((code,name,mkt,""),with_flow=with_flow)
                st.caption(f'가격 기준일: {r["date"]} | 공급처: {src} | 통화: {"KRW" if mkt in ("KR","KQ") else "USD"}')
                # 카드 폭을 넉넉히 두어 '1년 최고가' 라벨과 도움말 아이콘이 잘리지 않게 두 줄로 나눈다.
                price_row=st.columns(3)
                price_row[0].metric("종가",fmt(r["price"],mkt),f'{r["change"]:+.2f}%')
                high_gap=(r["price"]/r["hi52"]-1)*100 if r["hi52"] else None
                low_gap=(r["price"]/r["lo52"]-1)*100 if r["lo52"] else None
                price_row[1].metric("1년 최고가",fmt(r["hi52"],mkt),help="최근 252거래일(약 1년) 장중 고가 최고치")
                price_row[2].metric("1년 최저가",fmt(r["lo52"],mkt),help="최근 252거래일(약 1년) 장중 저가 최저치")
                power_row=st.columns(3)
                power_row[0].metric("분석 점수",r["score"] if r["score"] is not None else "시세 부족")
                power_row[1].metric("RSI14",fmt(r["rsi"]),f'{r["rsi_delta5"]:+.1f}p/5일' if r["rsi_delta5"] is not None else None)
                power_row[2].metric("ADX14",fmt(r["adx"]))
                st.caption("점수 유형: "+r["score_basis"]+
                           (f' | 현재가 위치: 1년 최고가 대비 {high_gap:+.1f}% · 1년 최저가 대비 {low_gap:+.1f}%'
                            if high_gap is not None and low_gap is not None else "")+
                           " | 1년 최고·최저는 최근 252거래일(약 1년) 장중 고가·저가 기준이며 상장 1년 미만 종목은 표시하지 않습니다.")
                qc=r["quote_check"]
                qc_state=quote_gate.classify(qc)
                qc_diff=quote_gate.difference_pct(qc)
                qc_diff_text=f'{qc_diff:.2f}%' if qc_diff is not None else '확인 불가'
                if qc_state==quote_gate.HOLD:
                    st.warning(f'보조 공급처 종가 차이 {qc_diff_text} — 2% 초과로 매수 판단 유보 ({qc.get("reason","")})')
                elif qc_state==quote_gate.WARN:
                    st.warning(f'보조 공급처 종가 차이 {qc_diff_text} — 2% 이하 소폭 차이는 참고 표시')
                elif qc_state==quote_gate.UNVERIFIED:
                    st.warning("종가 독립 검증 불가: "+str(qc.get("reason","")))
                else:
                    st.caption(f'같은 거래일 보조 종가 대조 통과(차이 {qc_diff_text}). 공식 확정 종가 검증은 아닙니다.')
                st.subheader("🧭 전략형 매매계획 · 가격·손절·익절")
                lab_file=Path("data/strategy-lab-latest.json")
                adopted=None
                holdout_eligible=False
                if lab_file.exists():
                    try:
                        lab_data=json.loads(lab_file.read_text(encoding="utf-8"))
                        market_lab=lab_data.get("markets",{}).get(mkt,{})
                        adopted=market_lab.get("selected_for_diagnostic")
                        holdout_eligible=bool(market_lab.get("research_eligible"))
                    except Exception:
                        adopted=None
                capital_for_plan=10_000_000.0 if mkt in ("KR","KQ") else 100_000.0
                draft=playbook(data,mkt,capital=capital_for_plan)
                if not draft["setups"]:
                    st.info("오늘의 돌파·눌림목·재상승 조건에 부합하는 신호가 없습니다. 무리한 신규 매수보다 관찰입니다.")
                else:
                    st.caption("다음 거래일 시가가 진입 허용범위에 있을 때만 재산정. 10거래일 보유 시뮬레이션 기준이며 확정 목표가 아님.")
                    idea_rows=[]
                    korean_names={"trend_breakout":"거래량 동반 고점 돌파",
                                  "trend_pullback":"상승추세 눌림목 반등",
                                  "momentum_reentry":"MACD 재상승 진입"}
                    for idea in draft["setups"]:
                        label=("과거 추가 연구 통과·실전 미승인" if holdout_eligible and adopted==idea["strategy"] else "과거 검증 미달·매수 보류")
                        idea_rows.append({"전략":korean_names.get(idea["strategy"],idea["strategy"]),
                           "검증 구분":label,"기준 종가":idea["signal_price"],
                           "익일 허용 매수가 하한":idea["entry_min"],
                           "익일 허용 매수가 상한":idea["entry_max"],
                           "계획 손절가":idea["stop"],"1차 목표가":idea["target"],
                           "계획 손익비":idea["risk_reward"],
                           "자금제한 최대 주수":idea["max_shares"],
                           "계획 손실":idea["planned_loss"],"계획 이익":idea["planned_profit"]})
                    st.dataframe(pd.DataFrame(idea_rows),hide_index=True,use_container_width=True)
                    st.warning("위 가격은 연구용 시나리오입니다. 익일 시가 확인 후 손익비·거래비용을 재산정해야 하며, 실제 주문 자동화는 비활성화되어 있습니다.")
                st.divider()
                with st.expander("💼 보유 종목 매도·손절·익절 금액 계산", expanded=False):
                    st.caption("실제 보유 평균단가·주수를 입력하여 각 가격대에서의 계획 손익을 계산합니다.")
                    h1,h2,h3=st.columns(3)
                    owned_entry=h1.number_input("내 평균 매수가",min_value=0.01,
                        value=float(r["price"]),key="owned_entry_"+mkt+"_"+code)
                    owned_shares=h2.number_input("보유 주수",min_value=1,
                        value=1,step=1,key="owned_shares_"+mkt+"_"+code)
                    exit_cost=h3.number_input("왕복 비용·슬리피지 (%)",min_value=0.0,
                        max_value=5.0,value=0.35,step=0.05,key="owned_fee_"+mkt+"_"+code)
                    rs=r.get("stop");rt=r.get("trade_target")
                    if rs and rt and rs<rt:
                        own1,own2=st.columns(2)
                        my_stop=own1.number_input("관리 손절가",min_value=0.01,
                            value=float(rs),key="owned_stop_"+mkt+"_"+code)
                        my_target=own2.number_input("관리 목표가",min_value=0.01,
                            value=float(rt),key="owned_target_"+mkt+"_"+code)
                        decision=position_review(entry=owned_entry,shares=owned_shares,
                            current=r["price"],stop=my_stop,target=my_target,
                            ma20=r.get("ma20"),macdh=float(data.MACDH.iloc[-1]),
                            cost_pct=exit_cost)
                        if decision["valid"]:
                            a1,a2,a3=st.columns(3)
                            a1.metric("현재 청산 시 추정손익",f'{decision["liquidation_net"]:+,.0f}')
                            a2.metric("손절 체결 시 추정손익",f'{decision["stop_net"]:+,.0f}')
                            a3.metric("목표 도달 시 추정손익",f'{decision["target_net"]:+,.0f}')
                            st.info(decision["decision"]+" · "+decision["why"])
                            st.caption(decision["cost_note"])
                        else:st.warning(decision["reason"])
                    else:st.info("손절가·익절가 산정 자료가 없어 보유 종목 손익 시나리오 계산을 보류합니다.")
                st.divider()
                st.subheader("종합 판단: "+r["signal"])
                st.write(r["reason"] or "강한 매수 조건 미충족")
                # 표와 같은 기준: 1차 예선 매수 신호라도 B+D+E·S+ 정예 4조건을 통과하지 못하면 표에는 🟡 관심으로 뜹니다.
                if mkt=="US":
                    us_info=us_research_badge.classify(data,us_index_row(),code)
                    st.caption("표의 🟢 매수(연구) 기준: "+us_info["label"]+" — 나스닥100 연구 기준(기대 승률 55% 안팎, 70% 매수 기준 ELITE-S+UPC와 별개).")
                elite_state,elite_reason=elite_badge.verdict(elite_snapshot,mkt,code)
                if mkt!="US" and signal_badge.stage_of(r["signal"])==signal_badge.BUY and elite_state!=elite_badge.PASSED:
                    st.caption(f"표의 🟢 매수 기준: B+D+E+S+ 판정 '{elite_state}'"
                               + (f" ({elite_reason})" if elite_reason else "")
                               + " — 그래서 종목별 표에는 🟡 관심으로 표시됩니다(1차 예선은 통과).")
                if r["technical_signal_before_gate"]!=r["signal"]:
                    st.caption("목표가·손익비 적용 전 기술 판단: "+r["technical_signal_before_gate"])
                if r["signal"] in ("상승 신호·매수 유보","기술상승·매수 유보(수급 미확인)"):
                    st.warning("매수 유보 사유: "+r["entry_reason"])
                else:
                    st.caption("매수 목표 검증: "+r["entry_reason"])
                if r["upside_pct"] is not None:
                    st.caption(f'통합 목표가까지 상승 여력: {r["upside_pct"]:.2f}%'+
                               (f' | 손절가 대비 기대손익비: {r["entry_rr"]:.2f}R' if r["entry_rr"] is not None else ""))
                if r["score"] is None:
                    st.warning("200일 시세·거래량 등 기술분석 기초 자료가 부족하여 점수 계산을 유보합니다.")
                elif mkt in ("KR","KQ") and r["flow_status"]!="정상":
                    st.info("수급 조회 실패: 이 점수는 외국인·기관 점수를 제외한 기술분석 환산점수입니다. 종합점수와 직접 비교하지 마세요.")
                st.caption(f'기술점수: {r["technical_score"] if r["technical_score"] is not None else "—"}/{r["technical_max"]}점 | 국내 수급 상태: {r["flow_status"]}')
                if mkt in ("KR","KQ"):
                    if flow_data:
                        fstats=flow_data["외국인"]; istats=flow_data["기관"]
                        st.dataframe(pd.DataFrame([
                            {"투자자":"외국인","5거래일 순매수(주)":fstats["5일"],"20거래일 순매수(주)":fstats["20일"]},
                            {"투자자":"기관","5거래일 순매수(주)":istats["5일"],"20거래일 순매수(주)":istats["20일"]}
                        ]).style.format({"5거래일 순매수(주)":"{:,.0f}","20거래일 순매수(주)":"{:,.0f}"}),hide_index=True,use_container_width=True)
                    elif flow_error:st.caption("수급 조회 불가: "+flow_error)
                metrics=st.columns(len(r["scores"]))
                for col,(label,points) in zip(metrics,r["scores"].items()):
                    col.metric(label,points if points is not None and (label!="거래량·OBV" or r["volume_available"]) else "자료 없음")
                st.caption("국내: 추세 25 + 모멘텀 25 + ADX 15 + 거래량·OBV 15 + 외국인·기관 20 | 미국: 추세 25 + 모멘텀 25 + ADX 20 + 거래량·OBV 30")
                v=data.tail(252)
                fig=make_subplots(rows=4,cols=1,shared_xaxes=True,row_heights=[.53,.15,.16,.16],vertical_spacing=.025)
                fig.add_trace(go.Candlestick(x=v.index,open=v.Open,high=v.High,low=v.Low,close=v.Close,name="주가"),row=1,col=1)
                for n,color in [(20,"#e9ae54"),(60,"#4d9cdf"),(120,"#21c7af"),(200,"#b683df")]:
                    fig.add_trace(go.Scatter(x=v.index,y=v[f"MA{n}"],name=f"{n}일선",line=dict(color=color,width=1.6)),row=1,col=1)
                fig.add_trace(go.Bar(x=v.index,y=v.Volume,name="거래량"),row=2,col=1)
                fig.add_trace(go.Scatter(x=v.index,y=v.RSI,name="RSI"),row=3,col=1)
                for y in (30,70):fig.add_hline(y=y,row=3,col=1,line_dash="dash")
                for column,label,color in [("ADX","ADX","#30c5b8"),("PDI","+DI","#6fcb6f"),("MDI","-DI","#df7373")]:
                    fig.add_trace(go.Scatter(x=v.index,y=v[column],name=label,line=dict(color=color)),row=4,col=1)
                fig.add_hline(y=25,row=4,col=1,line_dash="dash")
                for key,label,color in (("stop","손절 참고","#d94848"),("trade_target","1차 익절","#14885c"),
                                        ("trade_target2","2차 익절","#3476a1")):
                    if r[key] is not None:
                        fig.add_hline(y=r[key],row=1,col=1,line_dash="dot",line_color=color,
                                      annotation_text=label,annotation_position="top left")
                # 1년 최고·최저 구간을 차트 위에 옅은 점선으로 그려 현재가 위치를 바로 보이게 한다.
                # 라벨은 범례에 남겨 그림 밖으로 잘리지 않게 한다.
                for key,label,color in (("hi52","1년 최고가","#c9a227"),("lo52","1년 최저가","#5b8fc9")):
                    if r[key] is not None:
                        fig.add_trace(go.Scatter(x=[v.index[0],v.index[-1]],y=[r[key],r[key]],mode="lines",
                                                 name=f'{label} {fmt(r[key],mkt)}',
                                                 line=dict(color=color,width=1,dash="dashdot"),
                                                 hovertemplate=f'{label} %{{y:,.0f}}<extra></extra>'),
                                      row=1,col=1)
                fig.update_layout(height=840,xaxis_rangeslider_visible=False,margin=dict(l=8,r=8,t=18,b=8))
                st.plotly_chart(fig,use_container_width=True)
                st.subheader("익절·손절 매매 계획 (과거 10거래일 경로 기준)")
                p1,p2,p3,p4=st.columns(4)
                p1.metric("1차 익절 참고",fmt(r["trade_target"],mkt))
                p2.metric("2차 익절 참고",fmt(r["trade_target2"],mkt))
                p3.metric("손절폭",f'{r["stop_risk_pct"]:.2f}%' if r["stop_risk_pct"] is not None else "—")
                p4.metric("익절·손절 손익비",f'{r["entry_rr"]:.2f}R' if r["entry_rr"] is not None else "—")
                st.caption("익절 산정: "+r["trade_plan_basis"])
                if r["historical_net_expectancy_pct"] is not None:
                    st.caption(f'과거 동일 규칙 손절·익절 후 평균 순손익: '
                               f'{r["historical_net_expectancy_pct"]:+.2f}% '
                               f'(왕복비용 0.35% 가정, 향후 수익률 예측 아님)')
                if r["historical_target_first_pct"] is not None:
                    st.caption(f'과거 경로에서 1차 익절이 손절보다 먼저 관측된 비율 '
                               f'{r["historical_target_first_pct"]:.1f}% · 2차 {r["historical_second_first_pct"]:.1f}%'
                               f' · 손절 먼저 {r["historical_stop_first_pct"]:.1f}%'
                               ' (그 외는 기간 내 미도달; 향후 달성 확률 아님)')
                with st.expander("💰 실제 투입금액 대비 손절·익절 예상 금액",expanded=True):
                    unit="원" if mkt in ("KR","KQ") else "달러"
                    default_capital=10000000.0 if unit=="원" else 10000.0
                    capital=st.number_input("투입 가능한 최대 자금 ("+unit+")",min_value=1.0,
                        value=default_capital,step=100000.0 if unit=="원" else 100.0,
                        key="risk_capital_"+mkt)
                    risk_percent=st.slider("한 거래에서 감수할 최대 손절 위험 (% 자금)",
                        min_value=0.25,max_value=1.0,value=1.0,step=0.25,key="risk_percent_"+mkt)
                    trading_cost=st.number_input("왕복 비용·슬리피지 가정 (%)",
                        min_value=0.0,max_value=5.0,value=0.35,step=0.05,
                        key="risk_cost_"+mkt)
                    sizing=position_sizing(capital,r["price"],r["stop"],r["trade_target"],
                        risk_fraction=risk_percent/100,
                        round_trip_cost_fraction=trading_cost/100)
                    st.caption("실전 합격 전 연구용 수량 예시: 종목당 총자금 최대 20% · 거래당 계획손실 최대 1% · 갭 손실은 추가 발생 가능")
                    s1,s2,s3,s4=st.columns(4)
                    s1.metric("참고 매수수량",f'{sizing["shares"]:,}주')
                    s2.metric("예상 투자원금",f'{sizing["cost"]:,.2f} {unit}' if unit=="달러"
                              else f'{sizing["cost"]:,.0f} {unit}')
                    s3.metric("손절 시 계획손실",f'-{sizing["planned_loss"]:,.0f} {unit}'
                              if sizing["planned_loss"] is not None else "산정 불가")
                    s4.metric("1차 익절 시 계획수익",f'+{sizing["planned_profit"]:,.0f} {unit}'
                              if sizing["planned_profit"] is not None else "산정 불가")
                    st.caption("현재 종가를 가상의 진입 참고가로 사용합니다. 실제 다음 거래일 시가는 달라질 수 있습니다. 왕복 비용·슬리피지를 가정치로 반영하며 "
                               "세금·갭 하락·실제 체결·시장충격은 별개입니다. 손실이 계획보다 커질 수 있습니다.")
                st.caption("과거 저항 참고: "+fmt(r["integrated_target"],mkt)+" / 종합 근거: "+(r["target_evidence"] or "분석 가능한 자료 없음"))
                st.caption("과거 매물대 분석 방식: "+(r["volume_profile"] or "자료 부족")+
                           " | 외국인·기관: "+r["target_inputs"])
                m1,m2,m3,m4=st.columns(4)
                m1.metric("손절 참고",fmt(r["stop"],mkt))
                m2.metric("1차 저항 목표",fmt(r["target1"],mkt))
                m3.metric("2차 저항 목표",fmt(r["target2"],mkt))
                m4.metric("2R 손익비 참고",fmt(r["target"],mkt))
                st.caption("1차 저항 근거: "+(r["target1_basis"] or "현재가 위의 확인된 저항 없음")+
                           " | 2차 저항 근거: "+(r["target2_basis"] or "추가 저항 미확인"))
                st.caption("익절 참고가는 과거에 관찰된 10거래일 유리변동의 중앙값·75백분위이고, 저항 목표와는 별개입니다. "
                           "고가 도달이 실제 매매 수익이나 목표 달성 확률을 보장하지 않습니다. 손절 주문도 갭 하락 시 지정 금액으로 체결되지 않을 수 있습니다.")
                if r["target1_r"] is not None:
                    st.caption(f'1차 저항까지 손익비: {r["target1_r"]:.2f}R'+
                               (f' | 2차 저항까지: {r["target2_r"]:.2f}R' if r["target2_r"] is not None else ""))
                if code=="SOXL":
                    st.warning("SOXL은 일일 3배 레버리지 ETF입니다. 변동성이 크므로 과거 저항이 쉽게 무너질 수 있고 장기 보유 수익률은 기초지수의 단순 3배가 아닙니다.")
                if code in ("472150","0262B0"):
                    st.info("커버드콜 ETF의 저항 목표는 주가 기준입니다. 분배금을 포함한 총수익 목표가 아니며 분배락·분배정책을 별도로 고려해야 합니다.")
            except Exception as e:st.error(f"실제 시세 조회 실패: {e}")
    else:st.error("이 시장의 목록 데이터가 없습니다.")

with flow_tab:
    st.subheader("국내 기관·외국인 순매수")
    kr_entries=listing[active] if active in ("KR","KQ") else []
    if active=="US":
        st.info("미국 시장은 국내식 외국인·기관 순매수 집계를 적용하지 않습니다. 코스피 또는 코스닥을 선택하세요.")
    elif kr_entries:
        sel=st.selectbox("국내 종목",range(len(kr_entries)),key="flow_select_"+active,
                         format_func=lambda i:f"{kr_entries[i][1]} ({kr_entries[i][0]})")
        code=kr_entries[sel][0]
        if st.button("🏦 순매수 조회",key="flows_"+active):
            try:
                data,src=priced(code,active)
                result=flows(code,str(data.index[-1].date()))
                st.caption("KRX 수급 기준일 "+result["date"])
                flow_df=pd.DataFrame([{"구분":investor,**stats} for investor,stats in result.items() if investor in ("기관","외국인")])
                flow_cols={col:"{:,.0f}" for col in ("1일","5일","20일","연속 순매수일") if col in flow_df.columns}
                st.dataframe(flow_df.style.format(flow_cols,na_rep="—"),hide_index=True,use_container_width=True)
            except Exception as e:st.error(f"공개 수급 자료 조회 불가: {e}")
    elif active!="US":st.warning("이 국내 시장의 종목 구성을 조회하지 못했습니다.")

with guide_tab:
    st.caption("구성 출처 — 코스피: "+listing["KR_source"]+" · 코스닥: "+listing["KQ_source"]+" · 미국: "+listing["US_source"])
    st.markdown("""**종목 선정**
- 코스피: FinanceDataReader의 코스피 시가총액 상위 100 일반 종목을 조회합니다. *공식 코스피100 지수 편입종목과 동일하다고 주장하지 않습니다.*
- 코스닥: FinanceDataReader의 코스닥 시가총액 상위 100 일반 종목을 별도로 조회합니다. ETF·스팩·우선주를 제외하며 종목수 부족·시총 조회 실패 시 임의 목록으로 대체하지 않습니다.
- 나스닥: Nasdaq-100 지수에 편입된 약 100개 기업을 기준으로, 알파벳 복수 주식 종류는 GOOGL만 표시합니다. 공개 구성 목록 조회 실패 시 2026-11-13에 저장한 100종목 목록을 사용하고 출처를 명시합니다.
- 예외 상품: TIGER 배당커버드콜액티브(472150), TIGER 200커버드콜액티브(0262B0), SOXL을 항상 따로 포함합니다.

**종합 점수**
- **국내 100점:** 20·60·120·200일선 추세 25점, RSI/MACD 25점, ADX/DI 15점, 거래량·OBV 15점, 외국인·기관 5·20거래일 누적 순매수 20점
- **미국 100점:** 20·60·120·200일선 추세 25점, RSI/MACD 25점, ADX/DI 20점, 거래량·OBV 30점. 국내식 외국인·기관 수급은 적용하지 않습니다.
- **국내 수급 가점:** 외국인 5일·20일 누적, 기관 5일·20일 누적 순매수가 각각 양수이면 5점씩(총 20점). 음수와 실제 0은 0점, 자료 누락은 평가 불가
- **국내 수급 출처:** [K-Export Stars 외국인·기관 파생 집계](https://github.com/james-brand/korea-market-data), CC BY 4.0. 한국투자증권 API 기반 가공자료이며 원자료와 별개입니다. 공개 기준일이 7일 넘게 오래되면 자동으로 사용을 거절합니다. ETF는 집계 대상에서 제외될 수 있습니다.
- 수급 누락 시 **기술점수(80점 만점)를 100점으로 환산**해 표시하되, 점수 기준에 **기술환산(수급 제외)**이라고 구분합니다. 종합점수와 직접 비교하지 마세요.
- 변동성 보조: 볼린저밴드, ATR. 200일 가격·거래량 자료 부족 시 기술점수도 유보합니다.

**통합 목표가 산정 (규칙 기반, 제한된 과거 표본 검증만 시행)**
- **저항 가격 후보:** 직전 20·60·120·252일 고점, 3거래일 좌우 국소 고점, 현재가 위의 20·60·120일 이동평균선, 거래량 집중 가격대(일별 대표가격×거래량 히스토그램 근사). 가까운 가격대는 저항 구간 하나로 합칩니다.
- **거래량·돌파:** 현재가가 직전 20일 고점을 넘어가고 거래량이 20일 평균의 1.5배 이상인지 확인합니다.
- **상승 여건:** 20·60·120일 정배열, RSI 범위와 MACD 히스토그램 방향, 가까운 거래량 집중 저항 유무, 국내 주식은 외국인·기관의 5·20일 누적 순매수를 함께 평가합니다. 수급 미조회 시 **수급 제외**라고 명시합니다.
- **참고 저항 선택:** 과거 고점과 매물대는 가격 장애물로 따로 표시합니다. 이 저항값을 주요 익절가로 사용하지 않습니다. 익절 참고는 과거 완료된 10거래일 경로의 유리변동 중앙값·75백분위로 산정하며, 미래 수익이나 도달 확률 예측이 아닙니다.
- **매물대 제한:** 거래량 집중 가격대는 일봉 대표가격에 하루 거래량을 배정한 **근사치**입니다. 실제 가격별 체결량·매물대 분석과 동일하지 않습니다.
- **2R 손익비 목표:** ATR과 20일선을 참고해 정한 손절폭의 두 배를 현재가에 더한 값입니다. 통합 목표가와 별개입니다.
- **신규 매수 검증:** 기술적 매수 신호여도 과거 완료된 10거래일 가격 경로에서 관측한 유리변동 중앙값 2% 이상, 1차 익절/손절 손익비 1.2R 이상, 손절폭 12% 이하여야 매수 검토를 유지합니다. 자료가 부족하면 유보합니다. 수급 미확인은 별도 후보로 표시하고 과열·하락 경고를 우선합니다. 이 기준은 **백테스트로 우수성이 입증되지 않은 시험 운영값**입니다.
- **수급 조회 실패:** 기술점수가 60점 이상이면 **기술매수 후보·수급 미확인**으로 별도 표시하고, 목표·손익비 미달은 **기술상승·매수 유보(수급 미확인)**으로 표기합니다. 이를 외국인·기관 매수가 확인된 실제 **매수 검토**와 혼동하지 마세요. 수급 조회 설정을 바꾸면 이전 분석 결과와 별개로 저장됩니다.
- **ETF 주의:** SOXL의 3배 레버리지와 TIGER 커버드콜 ETF의 분배금·분배락은 저항 목표 산식에 반영되지 않습니다.

**🟢 매수 표시 기준 (2026-12-05 5패턴 합산 확대)**
- 🟢 매수는 **5패턴 합산 원신호**(고점 돌파형·눌림목 반등형·MACD 재상승형·눌림목 균형형·MACD 균형형 중 하나) + **B+D+E**(RISK_OFF 하드게이트·DART 공시·OpenDART 실적) + **S+ 4조건**을 모두 통과한 종목에만 표시합니다. S+ 4조건 = ① 종가가 60거래일 최고가 대비 -3% 이내 ② 거래량이 직전 20거래일 평균의 2.0배 이상 ③ 기관 5거래일 순매수 > 0(거래대금 대비) ④ RSI(14) 50~68. 하나라도 미달이거나 지표가 결측이면 🟢 매수를 주지 않습니다.
- 5패턴 합산은 감사가 200종목 전구간 점검에서 쓴 진입 패턴 합집합과 같습니다. 같은 종목·같은 날에 여러 패턴이 겹치면 한 건으로 세며, B+D+E·S+ 판정은 패턴과 무관하게 종목·신호일 단위로 동일합니다.
- S+ 4조건은 상단 B+D+E 필터가 쓰는 감사 `elite_filter_audit.elite_flags`의 `elite_plus`(S+)와 같은 정의이고, 라이브 값은 같은 규칙(`s_plus_pattern.py`)으로 매일 종가에서 계산합니다.
- 단계별 과거 성적(감사 2026-12-01, 개발구간): **B+D+E만 통과**는 코스피 31건 51.6%·코스닥은 채택 거래 0건이었습니다. **S+ 4조건**(감사 `ELITE+`, 5패턴 합산 기준)은 코스피 45건 66.7%·코스닥 16건 68.8%, 검증은 코스피 5건 80.0%·코스닥 0건입니다. 참고로 단일전략 표본은 코스피 26건 69.2%·코스닥 5건 80.0%입니다(표본이 얇아 참고용).
- 위 66~69%대는 감사에서 **B(시장국면) 위에 S+만 얹은 등급**의 값입니다. 표의 🟢 매수는 여기에 공시(D)·실적(E)까지 더한 더 좁은 집합이라, 69%대를 표의 조건 그대로의 승률로 읽으면 안 됩니다(그 조합은 감사에 별도 행이 없어 성적을 따로 주장하지 않습니다).
- 참고로 과거 매수 승률 74%대는 그 위 등급인 `ELITE-S+UPC`(S+ + 3방향 상승확률 게이트)의 **개발구간** 성적입니다: 코스피 31건 74.2%·검증 5건 80.0%, 코스닥 11건 72.7%·검증 0건, 코스피+코스닥 합산 42건 73.8%.
- 1차 예선만 통과했거나 S+가 미달인 종목은 🟡 관심으로 내리고, 원문 신호(예: 매수 검토)는 '매매 판단 상세' 열과 CSV에 그대로 남깁니다. 왜 내렸는지는 'B+D+E+S+ 판정' 열에 적습니다(예: 시장 위험국면·공시·실적 미달, S+ 조건 미달(거래량 20일평균 2.0배 · RSI 50~68), 매수 신호 없음).
- 🟢 매수 판정은 라이브 검사 대상(코스피 100 · 코스닥 100)의 오늘 종가 신호에서 계산하며 나스닥 종목에는 적용되지 않습니다(한국 공시·실적·수급 필요). 과거 성적의 감사 표본은 코스피·코스닥 각 30종목입니다. 나스닥은 아래 별도 연구 기준을 씁니다.

**🟢 매수(연구) 표시 기준 (나스닥100, 2026-12-03 추가)**
- 나스닥100은 공시(D)·실적(E)·국내 수급(S+)이 없어 코스피·코스닥 매수 기준을 쓸 수 없습니다. 대신 `us_etf_elite_audit.py`가 **개발구간(2016-01~2025-11)만 보고** 고른 눌림 규칙 `DIP_deep_idxpb_band`를 씁니다: 상승추세(종가>200일선, 60일선>200일선, 200일선 20일 상승, PDI>MDI) 안에서 종가가 20일선 아래 1.5~4% 눌렸다가(RSI≤55, 60일선 위) 전일 대비 반등하고, **QQQ가 200일선 위이면서 20일 수익률이 마이너스(지수 자체 조정)**일 때 다음 시가 매수합니다. 청산은 2.0R 목표·1.8 ATR 손절·최대 10거래일(`swing2.0`)입니다.
- 기대 성적: **개발 56.8%(74건, PF 1.38) · 검증 54.5%(11건) · 2026 진단 66.7%(6건)**. 검증 표본이 30건 미만이라 계속 '연구'로만 표기하며, **70% 매수 기준(ELITE-S+UPC)과 숫자를 섞지 않습니다.** 4,096개 조건 조합을 훑은 선택 편향, 오늘의 나스닥100 구성종목 기준 생존편향, 거래가 27개월에 몰리는 국면 편중이 있습니다.
- 원신호가 🔴 매도이거나 '시세 미검증·매수 보류'처럼 가격 확인이 안 된 행은 연구 기준을 통과해도 🟢 매수(연구)로 올리지 않습니다. 나머지 행은 기준 통과 시 🟢 매수(연구), 미통과 시 원신호가 🟢 매수였으면 🟡 관심으로 내리고 사유를 '나스닥100 연구 판정' 열에 적습니다.
- **TIGER 커버드콜 ETF 2종(472150·0262B0)과 SOXL은 표본 부족(기준 없음)**입니다. 472150은 2023-12-12 상장으로 개발구간 눌림 신호가 0건, 0262B0은 2026-11-10 상장(18봉)으로 검증 불가, SOXL은 3배 레버리지(ATR 5~7%)가 실행 손절 7% 상한에 걸려 개발 25~26건·검증 0건입니다. 이 종목들에는 🟢 매수(연구)가 뜨지 않습니다.
- 이 기준도 **연구용**이며 실전 매수 승인이 아닙니다. 2026 구간은 이미 여러 라운드에서 열람한 과거 자료입니다.
- RISK_OFF(지수 200일선 아래) 같은 시장 위험국면에서는 매수 후보가 0건이라 어떤 종목에도 🟢 매수가 뜨지 않습니다. 이는 고장이 아니라 쉬라는 신호입니다.

**시세 품질:** 동일 거래일 종가를 Yahoo 보조 시세와 대조하고 0.5% 초과 차이는 참고 경고로 표시합니다. **2% 초과 차이만 신규 매수 신호를 유보**합니다. 무료 시세는 공식 KRX 확정 종가와 대조하지 않았으며 OHLCV 전체의 정확성을 보증하지 않습니다. 실제 주문 전 증권사 종가·거래일을 확인하세요.

**주의사항:** 과거 7개 선정 종목 표본에서 검증한 결과로는 이 점수의 수익률 우위를 입증하지 못했습니다. 과거 수급과 거래비용이 없는 제한적 진단이며, 전략 수익률을 보장하지 않습니다. 무료 호스팅과 외부 데이터 공급자의 사정으로 일부 종목 조회가 실패할 수 있으며, 실시간 시세/정시 자동 갱신/자동매매 기능은 없습니다.""")

    audit100_path=Path("data/trade-strategy-audit.json")
    if audit100_path.exists():
        try:
            audit100=json.loads(audit100_path.read_text(encoding="utf8"))
            intended=audit100.get("requested_tickers",7)
            verified=audit100.get("analysed_tickers")
            with st.expander("📊 코스피·코스닥·나스닥 각 100종목 (총 300종목) 백테스트",expanded=False):
                if intended!=300:
                    st.info("300종목 검증 결과는 아직 저장되지 않았습니다. 아래 정보는 최신 완료된 이전 표본 자료입니다.")
                else:
                    st.caption(f'검증 기준일(UTC) {audit100.get("time_utc","—")} '
                               f'| 요청 {intended}종목 · 분석 {verified}종목 · 실패 {audit100.get("failed_tickers")}종목 '
                               f'| 매매 신호 {audit100.get("total_trades",0)}건')
                    gate=audit100.get("release_gate",{})
                    if not gate:
                        st.warning("실전 판매용 독립 검증은 아직 완료되지 않았습니다. 과거 구간 재검증만으로 합격을 선언하지 않습니다.")
                    if gate:
                        if gate.get("status")=="EXPLORATORY_PASS_NOT_INDEPENDENT":
                            st.warning("과거 구간을 다시 사용한 탐색적 수익 기준은 충족했지만, 이미 살펴본 기간이므로 "
                                       "독립 검증 합격이나 실제 판매 승인으로 인정하지 않습니다.")
                        elif gate.get("status")=="PASS" and gate.get("independent_validation_passed"):
                            st.success("독립 검증 수익 기준 통과. 규제·데이터 사용권과 실제 운영 검사는 별도입니다.")
                        else:
                            st.error("투자전략 성과 검증: 미통과 — 실제 운용/유료 판매를 위한 기준에 미달합니다. "
                                     f"검증 구간 매매 건수 {gate.get('holdout_trades','—')}건 "
                                     f"(최소 {gate.get('minimum_holdout_trades',50)}건).")
                    aggregate=audit100.get("aggregate",{})
                    c1,c2,c3=st.columns(3)
                    c1.metric("총 매매 거래",f'{audit100.get("total_trades",0):,}건')
                    c2.metric("매매 승률",f'{aggregate["win_rate_pct"]:.2f}%' if aggregate.get("win_rate_pct") is not None else "측정 불가")
                    c3.metric("평균 거래 순수익률",f'{aggregate["mean_trade_net_pct"]:+.2f}%' if aggregate.get("mean_trade_net_pct") is not None else "측정 불가")
                    st.caption(f'시점별 전체 판정 기록 {audit100.get("historical_decision_count","—")}회 · 왕복비용 {audit100.get("round_trip_cost_pct",0.35)}% 가정')
                    walk=audit100.get("variant_holdout_audit",{})
                    if walk.get("results"):
                        st.markdown("**손절·익절 전략 비교 (과거/검증 구간을 날짜로 분리)**")
                        st.caption(f'분리 기준일: {walk.get("split_date")} | 이전 구간에서 검토하고 이후 구간은 별도로 공개')
                        versions={"TAKE_STOP":"현행 익절·손절",
                                  "HOLD_10":"10거래일 보유",
                                  "STOP_10":"고정 손절 + 10일 보유",
                                  "HALF_TRAIL":"절반 익절 + 나머지 추적손절"}
                        table=[]
                        for variant,label in versions.items():
                            dev=walk["results"].get("development",{}).get(variant,{})
                            hold=walk["results"].get("holdout",{}).get(variant,{})
                            table.append({"전략":label,"과거 건수":dev.get("n"),
                                          "과거 평균 순수익 %":dev.get("mean_net_return_pct"),
                                          "검증 건수":hold.get("n"),
                                          "검증 평균 순수익 %":hold.get("mean_net_return_pct"),
                                          "검증 승률 %":hold.get("win_rate_pct")})
                        st.dataframe(pd.DataFrame(table),hide_index=True,use_container_width=True)
                        st.caption("검증 구간이 단순 보유보다 좋지 않다면 매매전략을 합격 처리하지 않습니다. "
                                   "종목 구성 생존편향과 같은 종목의 반복 거래 등 한계는 그대로 남습니다.")
                    directions=audit100.get("signal_direction_audit",{})
                    if directions:
                        st.markdown("**매매 판단별 실제 10거래일 후 방향 비교**")
                        st.dataframe(pd.DataFrame([{"판정":signal,**values} for signal,values in directions.items()]),
                                     hide_index=True,use_container_width=True)
                    for market,stats in audit100.get("per_market",{}).items():
                        st.caption(f'{market}: 종목 {stats.get("analysed")}/{stats.get("requested")} · 거래 {stats.get("trades")}')
                        if stats.get("signal_direction_audit"):
                            st.dataframe(pd.DataFrame([{"판정":signal,**values}
                                                      for signal,values in stats["signal_direction_audit"].items()]),
                                         hide_index=True,use_container_width=True)
                    outcomes=[{"시장·종목":k,"종목명":v.get("name",""),"거래 수":v.get("trades",0),
                               "평균 순수익률 %":v.get("mean_trade_net_pct"),
                               "승률 %":v.get("win_rate_pct"),
                               "오류":v.get("error","")}
                              for k,v in audit100.get("tickers",{}).items()]
                    if outcomes:st.dataframe(pd.DataFrame(outcomes),hide_index=True,use_container_width=True)
                    st.warning("현 시총순 상위 종목을 과거로 되돌린 표본이므로 생존편향이 있습니다. "
                               "과거 수급 부재·동시 보유·시장충격·지수 대비 초과성과 검증이 빠져 있습니다. "
                               "유료 판매의 정확성·성과 인증 결과로 사용할 수 없습니다.")
        except Exception as e:
            st.warning("300종목 백테스트 결과 조회 오류: "+str(e)[:120])
    with st.expander("🧪 시세 교차확인·과거신호 검증 결과 (제한된 표본)",expanded=False):
        audit_path=Path("data/accuracy-audit.json")
        if audit_path.exists():
            audit=json.loads(audit_path.read_text(encoding="utf8"))
            st.caption("진단 수행 시각(UTC): "+audit.get("as_of_utc","미상")+
                       " — 표본 7개 종목, 공식 거래소 종가 검증 및 시장 전체 백테스트 아님")
            quote_rows=[{"시장":q["market"],"종목코드":q["ticker"],
                         "보조 종가 검증":q["comparison"].get("status"),
                         "시세 차이 %":q["comparison"].get("relative_difference_pct")}
                        for q in audit.get("quote_comparisons",[])]
            if quote_rows:
                st.dataframe(pd.DataFrame(quote_rows),hide_index=True,use_container_width=True)
            back=audit.get("backtest",{})
            pooled=back.get("pooled_selected_sample",{})
            st.caption(f'과거 10거래일 후 수익률의 전체 표본: {back.get("total_observations","—")}건 '
                       "— 표본 선정 편향·관측기간 중복·거래비용·과거 수급 미반영")
            if pooled:
                st.dataframe(pd.DataFrame([{"신호":signal,**values} for signal,values in pooled.items()]),
                             hide_index=True,use_container_width=True)
            st.warning("이 제한적 진단에서 통합 목표가·매수판단의 우수성은 입증되지 않았습니다. 실제 주문 전 공식 확정 시세를 따로 대조해야 합니다.")
        else:
            st.info("자동 진단 파일이 생성되지 않아 검증 결과를 표시할 수 없습니다.")

with theme_tab:
    # 🔥 테마·급등 레이더: 기존 🟢 매수 모델과 분리된 별도 탭·별도 데이터 파일.
    # 매수 탭과 같은 패널을 두 번 그리므로 위젯 key가 겹치지 않게 key_prefix를 붙인다.
    # 렌더 실패가 앱 전체를 멈추지 않도록 여기서만 예외를 잡는다.
    try:
        _theme_state_key="results_v26_"+active+("_flow" if with_flow else "_tech")
        _theme_rows=list((st.session_state.get(_theme_state_key) or {}).get("rows",{}).values())
        _theme_badges=theme_radar_panel.buy_badge_lookup(_theme_rows,elite_snapshot,active,live=bde_live)
        theme_radar_panel.render(st,key_prefix="theme_tab_",buy_badges=_theme_badges)
    except Exception as exc:st.error(f"테마·급등 레이더 화면을 그리지 못했습니다({type(exc).__name__}).")

with ledger_tab:
    # 📒 실전 신호 기록부: 매일 갱신이 남긴 실전 누적 신호와 5·10거래일 결과를 별도 탭에서 보여 준다.
    # 실전 🟢 매수 신호가 0건이면 가짜 기록 없이 안내문만 띄운다.
    try:live_panels.render_signal_ledger(st)
    except Exception as exc:st.error(f"실전 신호 기록부 화면을 그리지 못했습니다({type(exc).__name__}).")
