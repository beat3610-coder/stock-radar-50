"""매수 탭의 🔥 테마·급등 레이더 통합 + 교차 신호(🟢 매수·🟡 관심 ↔ 🔥 급등 A/B) 회귀 테스트.

지키려는 것:
  1. 매수 탭(ranking_page) 안에서 기존 매수 표·CSV 아래에 구분선과 함께 레이더가 그려진다.
  2. 같은 패널을 매수 탭과 🔥 테마 탭에서 두 번 그려도 key_prefix로 위젯 key가 겹치지 않는다.
  3. 기존 🟢 매수·🟡 관심과 급등 A안/B안에 동시에 걸린 종목은
     '🟢 매수 + 🔥 급등 A안' 같은 교차 라벨로 표와 레이더 양쪽에 함께 남는다(표시 전용).
  4. 교차 판정은 표 화면과 같은 배지 경로(signal_badge → elite_badge.judge)를 쓰고,
     기준일이 오래됐거나 RISK_OFF인 라이브 파일은 주장하지 않는다.
"""
import json
import os
from pathlib import Path

import pandas as pd
import pytest

import theme_radar_panel as tr


# --------------------------------------------------------------------------- #
# fixtures (네트워크 없음)
# --------------------------------------------------------------------------- #
def _row_a(code="012330", name="현대모비스"):
    return {"code": code, "name": name, "price": 409000, "change_pct": 4.07, "amount_eok": 628.0,
            "vol_mult": 6.9, "stop_price": 388550, "reason": "20일 신고가 돌파", "c_band": True}


def _row_b(code="115440", name="우리넷"):
    return {"code": code, "name": name, "price": 12630, "change_pct": 9.54, "amount_eok": 200.0,
            "vol_mult": 23.7, "amt_rank": 17, "stop_price": 11998, "reason": "첫 급등"}


def _live(a=None, b=None, signals=None, regime="NEUTRAL", bar_date="2026-12-18"):
    return {
        "scanned_at": "2026-12-18T09:26:18+09:00",
        "session": "장중", "universe_count": 1456, "pool": 43,
        "universe_hist_through": "2026-12-17",
        "A": list(a or []), "B": list(b or []),
        "cohorts": {
            "KOSPI": {"signal_bar_date": bar_date,
                      "diagnostics": {"market_regime": regime},
                      "today_signals": list(signals or []),
                      "selected_label": "B+D+E"},
        },
    }


def _signal(ticker, buy=True, name=None):
    return {"ticker": ticker, "name": name or f"종목{ticker}",
            "stages": {"B+D+E": {"accepted": bool(buy)}},
            "elite": {"s_plus": bool(buy), "missing": []}}


def _snap(passed=None, fresh=True):
    return {
        "status": "ok", "bar_date": "2026-12-18", "age_days": 0 if fresh else 30, "fresh": fresh,
        "cohorts": {
            "KOSPI": {"passed": dict(passed or {}), "reasons": {},
                      "instruments": set(passed or {}), "bar_date": "2026-12-18",
                      "regime": "NEUTRAL", "selected": "B+D+E"},
            "TIGER_ETF": {"passed": {}, "reasons": {}, "instruments": set(),
                          "bar_date": "2026-12-18", "regime": "NEUTRAL", "selected": "A"},
            "KOSDAQ": {"passed": {}, "reasons": {}, "instruments": set(),
                       "bar_date": "2026-12-18", "regime": "NEUTRAL", "selected": "D"},
        },
    }


def _premarket():
    return {"scanned_at": "2026-12-21T08:44:52+09:00", "window": {}, "pool": {"pool_size": 3},
            "items": [{"code": "012330", "name": "현대모비스", "type": "뉴스",
                       "time": "2026-12-21T08:35+09:00", "reason": "뉴스 · 목표가",
                       "title": "좋은 뉴스", "url": "https://example.com/1"}]}


# --------------------------------------------------------------------------- #
# 1. 라벨 조합·밴드 계산
# --------------------------------------------------------------------------- #
def test_radar_bands_merges_a_and_b_for_same_code():
    live = _live(a=[_row_a("012330"), _row_a("122640", "예스티")],
                 b=[_row_b("012330"), _row_b("115440", "우리넷")])
    assert tr.radar_bands(live) == {"012330": ["A안", "B안"], "122640": ["A안"], "115440": ["B안"]}
    assert tr.radar_bands(None) == {}
    assert tr.radar_bands({}) == {}


def test_combined_label_shows_both_strategies():
    assert tr.combined_label("🟢 매수", ["A안"]) == "🟢 매수 + 🔥 급등 A안"
    assert tr.combined_label("🟡 관심", ["B안"]) == "🟡 관심 + 🔥 급등 B안"
    assert tr.combined_label("🟢 매수", ["A안", "B안"]) == "🟢 매수 + 🔥 급등 A안·B안"
    assert tr.combined_label("🟢 매수", pre=True) == "🟢 매수 + 📰 장전 재료"
    assert tr.combined_label(None, None) == tr.NO_OVERLAP
    # 국내 코드는 짧은 숫자도 6자리로 맞춘다.
    assert tr._code(5930) == "005930" and tr._code("012330.0") == "012330"


# --------------------------------------------------------------------------- #
# 2. 교차 종목 · 표 사본
# --------------------------------------------------------------------------- #
def test_overlap_rows_only_returns_codes_in_both_buy_and_radar():
    live = _live(a=[_row_a("012330", "현대모비스"), _row_a("122640", "예스티")],
                 b=[_row_b("115440", "우리넷")])
    rows = tr.overlap_rows({"012330": "🟢 매수", "115440": "🟡 관심", "005930": "🟢 매수"}, live)
    by_code = {r["코드"]: r for r in rows}
    assert set(by_code) == {"012330", "115440"}            # 005930은 레이더에 없음, 122640은 매수 판정 없음
    assert by_code["012330"][tr.OVERLAP_COLUMN] == "🟢 매수 + 🔥 급등 A안"
    assert by_code["115440"][tr.OVERLAP_COLUMN] == "🟡 관심 + 🔥 급등 B안"
    assert tr.overlap_rows({}, live) == []
    assert tr.overlap_rows(None, live) == []


def test_buy_table_overlap_labels_marks_only_overlapping_rows():
    frame = pd.DataFrame([{"코드": "012330", "종목": "현대모비스", "매매 판단": "🟢 매수"},
                          {"코드": "005930", "종목": "삼성전자", "매매 판단": "⚪ 관망"},
                          {"코드": "115440", "종목": "우리넷", "매매 판단": "🟡 관심"}])
    radar = {"012330": ["A안"], "115440": ["A안", "B안"]}
    labels = tr.buy_table_overlap_labels(frame, radar)
    assert labels == ["🟢 매수 + 🔥 급등 A안", tr.NO_OVERLAP, "🟡 관심 + 🔥 급등 A안·B안"]
    assert tr.buy_table_overlap_labels(pd.DataFrame(), radar) == []


def test_intraday_frame_adds_overlap_column_only_when_buy_badges_given():
    live = _live(a=[_row_a("012330", "현대모비스"), _row_a("122640", "예스티")],
                 b=[_row_b("115440", "우리넷")])
    plain = tr._intraday_frame(live["A"])
    assert tr.OVERLAP_COLUMN not in plain.columns
    bands = tr.radar_bands(live)
    frame_a = tr._intraday_frame(live["A"], buy_badges={"012330": "🟢 매수"}, bands=bands)
    assert list(frame_a.columns[:3]) == ["종목", "코드", tr.OVERLAP_COLUMN]
    assert list(frame_a[tr.OVERLAP_COLUMN]) == ["🟢 매수 + 🔥 급등 A안", tr.NO_OVERLAP]
    assert "C안(3~5일)" in frame_a.columns and "손절(−5%)" in frame_a.columns
    frame_b = tr._intraday_frame(live["B"], show_rank=True,
                                 buy_badges={"115440": "🟡 관심"}, bands=bands)
    assert list(frame_b.columns[:3]) == ["종목", "코드", tr.OVERLAP_COLUMN]
    assert frame_b.iloc[0][tr.OVERLAP_COLUMN] == "🟡 관심 + 🔥 급등 B안"
    assert "거래대금 순위" in frame_b.columns


def test_premarket_frame_marks_overlap_with_buy_badge():
    items = _premarket()["items"]
    plain = tr._premarket_frame(items)
    assert tr.OVERLAP_COLUMN not in plain.columns
    frame = tr._premarket_frame(items, buy_badges={"012330": "🟢 매수"})
    assert frame.iloc[0][tr.OVERLAP_COLUMN] == "🟢 매수 + 📰 장전 재료"
    other = tr._premarket_frame(items, buy_badges={})
    assert other.iloc[0][tr.OVERLAP_COLUMN] == tr.NO_OVERLAP


# --------------------------------------------------------------------------- #
# 3. 매수 판정 사본(세션 행 · 저장 라이브 파일)
# --------------------------------------------------------------------------- #
def test_buy_stage_lookup_from_rows_uses_same_badge_path_as_table():
    rows = [
        {"코드": "012330", "종목": "현대모비스", "매매 판단": "매수 검토"},        # 정예 통과 → 🟢 매수
        {"코드": "035420", "종목": "NAVER", "매매 판단": "매수 검토"},           # 정예 미통과 → 🟡 관심
        {"코드": "005930", "종목": "삼성전자", "매매 판단": "상승 신호·매수 유보"},  # 원신호 관심 → 🟡 관심
        {"코드": "000660", "종목": "SK하이닉스", "매매 판단": "매수 보류"},       # ⚪ 관망 → 제외
    ]
    stages, seen = tr.buy_stage_lookup_from_rows(rows, _snap({"012330": "현대모비스"}), "KR")
    assert stages == {"012330": "🟢 매수", "035420": "🟡 관심", "005930": "🟡 관심"}
    assert seen == {"012330", "035420", "005930", "000660"}
    assert tr.buy_stage_lookup_from_rows([], _snap(), "KR") == ({}, set())


def test_live_lookup_reads_today_signals_and_skips_risk_off_or_stale():
    live = _live(signals=[_signal("012330", buy=True, name="현대모비스"),
                          _signal("115440", buy=False, name="우리넷")])
    snap = _snap({"012330": "현대모비스"})
    assert tr.buy_stage_lookup_from_live(live, snap) == {"012330": "🟢 매수", "115440": "🟡 관심"}
    # 같은 종목에 🟢 매수·🟡 관심 행이 섞이면 🟢 매수를 남긴다.
    mixed = _live(signals=[_signal("012330", buy=False), _signal("012330", buy=True)])
    assert tr.buy_stage_lookup_from_live(mixed, snap) == {"012330": "🟢 매수"}
    # RISK_OFF 코호트는 신규 진입 차단 → 비운다.
    assert tr.buy_stage_lookup_from_live(_live(signals=[_signal("012330")], regime="RISK_OFF"), snap) == {}
    # 기준일이 오래된 라이브 파일은 아무것도 주장하지 않는다.
    assert tr.buy_stage_lookup_from_live(live, _snap(fresh=False)) == {}
    assert tr.buy_stage_lookup_from_live(None, snap) == {}
    assert tr.buy_stage_lookup_from_live({"cohorts": {}}, snap) == {}


def test_live_lookup_follows_active_market_cohorts():
    live = _live(signals=[_signal("012330", buy=True)])
    live["cohorts"]["KOSDAQ"] = {"signal_bar_date": "2026-12-18",
                                  "diagnostics": {"market_regime": "NEUTRAL"},
                                  "today_signals": [_signal("115440", buy=False)],
                                  "selected_label": "D"}
    snap = _snap({"012330": "현대모비스"})
    assert tr.buy_stage_lookup_from_live(live, snap, "KR") == {"012330": "🟢 매수"}
    assert tr.buy_stage_lookup_from_live(live, snap, "KQ") == {"115440": "🟡 관심"}
    assert tr.buy_stage_lookup_from_live(live, snap, "US") == {}
    # 세션 행이 없으면 buy_badge_lookup도 활성 시장 코호트만 본다.
    assert tr.buy_badge_lookup([], snap, "KQ", live=live) == {"115440": "🟡 관심"}


def test_buy_badge_lookup_prefers_session_rows_and_falls_back_to_live():
    live = _live(signals=[_signal("012330", buy=False), _signal("115440", buy=False),
                          _signal("068270", buy=False, name="셀트리온")])
    snap = _snap({"012330": "현대모비스"})
    session_rows = [
        {"코드": "012330", "종목": "현대모비스", "매매 판단": "매수 검토"},   # 세션 표: 🟢 매수
        {"코드": "115440", "종목": "우리넷", "매매 판단": "매수 보류"},       # 세션 표: ⚪ 관망 → live 값 제거
    ]
    assert tr.buy_badge_lookup(session_rows, snap, "KR", live=live) == {
        "012330": "🟢 매수", "068270": "🟡 관심"}


# --------------------------------------------------------------------------- #
# 4. render: key_prefix로 두 화면 key 분리 + 교차 라벨 표시
# --------------------------------------------------------------------------- #
class _Col:
    def __init__(self, st):
        self._st = st

    def metric(self, label, value, help=None):
        self._st.metrics.append((label, value))

    def subheader(self, text, **kw):
        self._st.subheaders.append(text)

    def caption(self, text, **kw):
        self._st.captions.append(text)

    def button(self, label, **kw):
        self._st.buttons.append(kw.get("key"))
        return False


class _ColumnConfig:
    @staticmethod
    def LinkColumn(*args, **kwargs):
        return None

    @staticmethod
    def TextColumn(*args, **kwargs):
        return None

    @staticmethod
    def NumberColumn(*args, **kwargs):
        return None


class _FakeST:
    def __init__(self):
        self.session_state = {}
        self.subheaders, self.captions, self.markdowns = [], [], []
        self.infos, self.warnings, self.errors, self.metrics = [], [], [], []
        self.buttons, self.dataframes = [], []
        self.column_config = _ColumnConfig()

    def subheader(self, text, **kw):
        self.subheaders.append(text)

    def caption(self, text, **kw):
        self.captions.append(text)

    def markdown(self, text, **kw):
        self.markdowns.append(text)

    def info(self, text, **kw):
        self.infos.append(text)

    def warning(self, text, **kw):
        self.warnings.append(text)

    def error(self, text, **kw):
        self.errors.append(text)

    def metric(self, label, value, help=None):
        self.metrics.append((label, value))

    def columns(self, spec):
        count = spec if isinstance(spec, int) else len(spec)
        return [_Col(self) for _ in range(count)]

    def dataframe(self, frame, **kw):
        self.dataframes.append((kw.get("key"), frame))

    def button(self, label, **kw):
        self.buttons.append(kw.get("key"))
        return False

    def expander(self, label, expanded=False):
        st = self

        class _Ctx:
            def __enter__(self_inner):
                return st

            def __exit__(self_inner, *args):
                return False

        return _Ctx()


def _patch_payloads(monkeypatch, live):
    pre = _premarket()

    def fake_load(name, timestamp_key="scanned_at"):
        return (pre if name.startswith("premarket") else live), "테스트"

    monkeypatch.setattr(tr, "load_payload", fake_load)


def test_render_uses_distinct_key_prefixes_and_shows_overlap(monkeypatch):
    live = _live(a=[_row_a("012330", "현대모비스")], b=[_row_b("115440", "우리넷")])
    _patch_payloads(monkeypatch, live)
    buy_tab, theme_tab = _FakeST(), _FakeST()
    tr.render(buy_tab, key_prefix="buy_tab_", buy_badges={"012330": "🟢 매수", "115440": "🟡 관심"})
    tr.render(theme_tab, key_prefix="theme_tab_", buy_badges={"012330": "🟢 매수"})

    keys_buy = set(buy_tab.buttons) | {key for key, _ in buy_tab.dataframes}
    keys_theme = set(theme_tab.buttons) | {key for key, _ in theme_tab.dataframes}
    assert None not in keys_buy and None not in keys_theme        # 모든 요소에 명시 key
    assert keys_buy.isdisjoint(keys_theme)                        # 두 탭 사이 key 충돌 없음
    assert "buy_tab_theme_radar_scan_now" in buy_tab.buttons
    assert "theme_tab_theme_radar_scan_now" in theme_tab.buttons

    # 급등 관찰 목록은 종목별 카드(마크다운)로 그려지고, 기존 매수 배지가 같은 종목에 붙는다.
    cards = [text for text in buy_tab.markdowns if "border-radius:14px" in text]
    assert len(cards) == 2
    assert any("현대모비스" in card and "기존 목록에도 있음: 🟢 매수" in card for card in cards)
    assert any("우리넷" in card and "기존 목록에도 있음: 🟡 관심" in card for card in cards)
    # 장전 재료 표는 교차 라벨 열을 유지한다.
    tables = {key: frame for key, frame in buy_tab.dataframes}
    assert tables["buy_tab_theme_radar_premarket"].iloc[0][tr.OVERLAP_COLUMN] == "🟢 매수 + 📰 장전 재료"
    assert not buy_tab.errors and not theme_tab.errors

    # 테마 탭은 넘긴 배지(012330만 🟢 매수)만 카드에 붙인다.
    theme_cards = [text for text in theme_tab.markdowns if "border-radius:14px" in text]
    assert any("현대모비스" in card and "기존 목록에도 있음: 🟢 매수" in card for card in theme_cards)
    assert any("우리넷" in card and "기존 목록에도 있음" not in card for card in theme_cards)
    tables_theme = {key: frame for key, frame in theme_tab.dataframes}
    assert tables_theme["theme_tab_theme_radar_premarket"].iloc[0][tr.OVERLAP_COLUMN] == "🟢 매수 + 📰 장전 재료"


def test_render_without_buy_badges_keeps_original_tables(monkeypatch):
    live = _live(a=[_row_a("012330", "현대모비스")], b=[_row_b("115440", "우리넷")])
    _patch_payloads(monkeypatch, live)
    st = _FakeST()
    tr.render(st)
    assert "theme_radar_scan_now" in st.buttons
    assert st.dataframes and all(tr.OVERLAP_COLUMN not in frame.columns for _, frame in st.dataframes)
    assert not any("교차 신호" in text for text in st.captions)


def test_two_tabs_render_in_streamlit_without_duplicate_widget_error(tmp_path):
    from streamlit.testing.v1 import AppTest

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    live = _live(a=[_row_a("012330", "현대모비스")], b=[_row_b("115440", "우리넷")])
    (data_dir / "theme-radar-latest.json").write_text(json.dumps(live, ensure_ascii=False), encoding="utf-8")
    (data_dir / "premarket-news-latest.json").write_text(
        json.dumps(_premarket(), ensure_ascii=False), encoding="utf-8")
    repo = os.getcwd()
    script = tmp_path / "buy_theme_app.py"
    script.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {repo!r})\n"
        "import streamlit as st\n"
        "import theme_radar_panel as tr\n"
        f"tr.DATA_DIR = Path({str(data_dir)!r})\n"
        "tr._read_remote = lambda name: None\n"
        "tabs = st.tabs(['📋 선택 시장 분석', '🔥 테마·급등 레이더'])\n"
        "with tabs[0]:\n"
        "    tr.render(st, key_prefix='buy_tab_', buy_badges={'012330': '🟢 매수', '115440': '🟡 관심'})\n"
        "with tabs[1]:\n"
        "    tr.render(st, key_prefix='theme_tab_', buy_badges={'012330': '🟢 매수'})\n",
        encoding="utf-8")
    at = AppTest.from_file(str(script), default_timeout=30).run()
    assert not at.exception, [str(x.message) for x in at.exception]
    # 두 탭 모두 카드에 기존 매수 배지를 붙이고, 위젯 key는 서로 겹치지 않는다.
    card_texts = [str(m.value) for m in at.markdown if "border-radius:14px" in str(m.value)]
    assert any("현대모비스" in text and "기존 목록에도 있음: 🟢 매수" in text for text in card_texts)
    button_keys = [b.key for b in at.button]
    assert "buy_tab_theme_radar_scan_now" in button_keys and "theme_tab_theme_radar_scan_now" in button_keys
    overlap_frames = [d.value for d in at.dataframe
                      if tr.OVERLAP_COLUMN in list(getattr(d.value, "columns", []))]
    assert overlap_frames
    assert any("🟢 매수 + 📰 장전 재료" in list(frame[tr.OVERLAP_COLUMN]) for frame in overlap_frames)


# --------------------------------------------------------------------------- #
# 5. app.py 배선(매수 탭 안 + 두 탭 서로 다른 key_prefix)
# --------------------------------------------------------------------------- #
def test_app_wires_theme_radar_into_buy_tab_with_distinct_prefixes():
    source = (Path(__file__).resolve().parent.parent / "app.py").read_text(encoding="utf-8")
    rank_start = source.index("def ranking_page(mkt):")
    rank_end = source.index("with ranking_tab:ranking_page(active)")
    rank_body = source[rank_start:rank_end]
    # 매수 탭(ranking_page) 안: 기존 매수 표·전체 구성 종목 아래에 레이더를 그린다.
    assert 'theme_radar_panel.render(st,key_prefix="buy_tab_",buy_badges=buy_badges)' in rank_body
    assert rank_body.index('theme_radar_panel.render(st,key_prefix="buy_tab_"') > rank_body.index("전체 구성 종목")
    # 교차 신호: 매수 표에 교차 라벨 열을 넣고, 판정 사본을 레이더에 넘긴다.
    assert "buy_table_overlap_labels" in rank_body
    assert "theme_radar_panel.OVERLAP_COLUMN" in rank_body
    assert "theme_radar_panel.buy_badge_lookup" in rank_body
    # 기존 🔥 테마 탭도 key_prefix를 붙여 같은 패널을 안전하게 한 번 더 그린다.
    theme_block = source[source.index("with theme_tab:"):]
    assert 'theme_radar_panel.render(st,key_prefix="theme_tab_",buy_badges=_theme_badges)' in theme_block
    assert "theme_radar_panel.render(st)\n" not in source
