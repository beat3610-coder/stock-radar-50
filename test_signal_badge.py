"""매매 판단 4단계 컬러 배지 표시 계층 테스트 (네트워크 없음).

지키려는 것:
  1. 원문 신호 표기가 모두 의도한 단계로 간다.
  2. 모르는 새 표기는 매수·매도로 보이지 않게 관망으로 떨어진다.
  3. 표 사본만 바뀌고 원본(CSV·세션)은 원문 signal을 유지한다.
  4. 배지 색은 단계마다 다르고, 라이트/다크 모두 배경·글자색이 들어간다.
"""
import pandas as pd

import signal_badge as sb


def test_known_signals_map_to_expected_stage():
    expected = {
        "강한 매수 검토": sb.BUY,
        "매수 검토": sb.BUY,
        "기술매수 후보·수급 미확인": sb.BUY,
        "연구용 매수 후보·실거래 미승인": sb.BUY,
        "상승 신호·매수 유보": sb.WATCH,
        "기술상승·매수 유보(수급 미확인)": sb.WATCH,
        "위험관리·매수 유보": sb.WATCH,
        "연구용 후보·위험조건 미충족": sb.WATCH,
        "과열·추격 주의": sb.WATCH,
        "매수 보류": sb.NEUTRAL,
        "중장기 추세 미확인·매수 유보": sb.NEUTRAL,
        "시세 미검증·매수 보류": sb.NEUTRAL,
        "종가 차이 큼·매수 보류": sb.NEUTRAL,
        "관찰": sb.NEUTRAL,
        "관찰·수급 미확인": sb.NEUTRAL,
        "데이터 부족": sb.NEUTRAL,
        "축소·매도 검토": sb.SELL,
        "하락 추세·매수 보류": sb.SELL,
    }
    for signal, stage in expected.items():
        assert sb.stage_of(signal) == stage, (signal, sb.stage_of(signal))


def test_engine_and_guard_labels_are_all_covered():
    """engine/trade_plan/risk_guard/app이 만들 수 있는 표기는 빠짐없이 매핑돼야 한다."""
    produced = [
        "데이터 부족", "기술매수 후보·수급 미확인", "관찰·수급 미확인",
        "강한 매수 검토", "매수 검토", "관찰", "과열·추격 주의",
        "축소·매도 검토", "매수 보류", "하락 추세·매수 보류",
        "기술상승·매수 유보(수급 미확인)", "상승 신호·매수 유보",
        "중장기 추세 미확인·매수 유보", "위험관리·매수 유보",
        "연구용 매수 후보·실거래 미승인", "연구용 후보·위험조건 미충족",
        "시세 미검증·매수 보류",
    ]
    missing = [s for s in produced if s not in sb.SIGNAL_STAGE]
    assert not missing, missing
    for stage in sb.STAGES:
        assert stage in [sb.SIGNAL_STAGE[s] for s in produced], stage


def test_unknown_labels_fall_back_safely():
    assert sb.stage_of("새로운 하락 경고") == sb.SELL
    assert sb.stage_of("신규 매수 검토 후보") == sb.BUY
    assert sb.stage_of("목표가 대기") == sb.NEUTRAL
    assert sb.stage_of(None) == sb.NEUTRAL
    assert sb.stage_of(float("nan")) == sb.NEUTRAL
    assert sb.stage_of("") == sb.NEUTRAL


def test_badge_frame_changes_only_the_copy():
    frame = pd.DataFrame({
        "구분": ["코스피 1위", "코스피 2위"],
        "매매 판단": ["매수 검토", "하락 추세·매수 보류"],
        "매매 판단 근거": ["목표 상승여력 5.0%", "200일선 하회"],
        "종가": [100.0, 50.0],
    })
    view = sb.badge_frame(frame)
    # 원본은 원문 그대로 (CSV·세션·감사용)
    assert list(frame["매매 판단"]) == ["매수 검토", "하락 추세·매수 보류"]
    assert sb.DETAIL_COLUMN not in frame.columns
    # 사본은 배지 + 원문 상세
    assert list(view["매매 판단"]) == [sb.BUY, sb.SELL]
    assert list(view[sb.DETAIL_COLUMN]) == ["매수 검토", "하락 추세·매수 보류"]
    # 원문 상세 열은 배지 열 바로 뒤에 온다.
    columns = list(view.columns)
    assert columns.index(sb.DETAIL_COLUMN) == columns.index("매매 판단") + 1
    # 나머지 열·행 순서·개수는 그대로
    assert list(view["종가"]) == [100.0, 50.0]
    assert len(view) == len(frame)


def test_badge_frame_keeps_non_default_index():
    frame = pd.DataFrame({"매매 판단": ["관찰", "강한 매수 검토"]}, index=["A", "B"])
    view = sb.badge_frame(frame)
    assert list(view.index) == ["A", "B"]
    assert view.loc["B", "매매 판단"] == sb.BUY
    assert view.loc["B", sb.DETAIL_COLUMN] == "강한 매수 검토"


def test_detail_first_moves_raw_column_to_front():
    columns = ["구분", "매매 판단", "매매 판단 상세", "코드", "업종"]
    assert sb.detail_first(columns) == ["매매 판단 상세", "구분", "매매 판단", "코드", "업종"]
    assert sb.detail_first(["구분", "코드"]) == ["구분", "코드"]


def test_stage_counts_and_filter():
    signals = pd.Series(["매수 검토", "관찰", "하락 추세·매수 보류", "상승 신호·매수 유보", None])
    counts = sb.stage_counts(signals)
    assert counts == {sb.BUY: 1, sb.WATCH: 1, sb.NEUTRAL: 2, sb.SELL: 1}
    view = sb.badge_frame(pd.DataFrame({"매매 판단": signals}))
    assert len(sb.filter_stage(view, "전체")) == 5
    assert len(sb.filter_stage(view, sb.BUY)) == 1
    assert len(sb.filter_stage(view, sb.WATCH)) == 1
    assert len(sb.filter_stage(view, sb.SELL)) == 1


def test_palette_differs_per_stage_and_theme():
    light = {sb.badge_css(stage, dark=False) for stage in sb.STAGES}
    dark = {sb.badge_css(stage, dark=True) for stage in sb.STAGES}
    assert len(light) == 4 and len(dark) == 4
    for css in light | dark:
        assert "background-color:" in css and "color:" in css and "font-weight:700" in css
    rows = {sb.row_css(stage, dark=False) for stage in sb.STAGES}
    assert len(rows) == 4


def test_styled_table_renders_badge_and_raw_text():
    frame = sb.badge_frame(pd.DataFrame({
        "종목": ["삼성전자", "A사"],
        "매매 판단": ["상승 신호·매수 유보", "축소·매도 검토"],
        "종가": [71000.0, 1200.0],
    }))
    styled = sb.style_badges(frame.style, frame, dark=False)
    html = styled.to_html().replace(" ", "").lower()
    assert sb.WATCH.replace(" ", "") in html and sb.SELL.replace(" ", "") in html
    assert "상승신호·매수유보" in html  # 원문은 상세 열에 그대로 남는다
    assert "#fde68a" in html and "#fecaca" in html  # 🟡, 🔴 배지 배경
    assert styled.to_html()  # 다크 테마도 렌더된다
    dark_html = sb.style_badges(frame.style, frame, dark=True).to_html().replace(" ", "").lower()
    assert "#854d0e" in dark_html and "#991b1b" in dark_html


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("signal_badge tests passed")
