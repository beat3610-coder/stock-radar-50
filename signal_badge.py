"""매매 판단(signal) 원문을 4단계 컬러 배지로 바꾸는 화면 전용 계층.

설계 원칙
- 내부 모델·필터·감사·CSV는 `signal` 원문을 그대로 쓴다. 여기서는 화면에 그릴
  사본만 배지로 바꾼다. 그래서 이 모듈은 engine/risk_guard/trade_plan을 건드리지 않는다.
- 배지 단계는 4개다: 🟢 매수 / 🟡 관심 / ⚪ 관망 / 🔴 매도.
- 원문 판단과 유보 사유는 `매매 판단 상세` 열(상세 펼침)과 CSV에 그대로 남는다.
- 라이트·다크 테마 모두에서 글자가 읽히도록 배지 배경/글자색을 테마별로 고른다.
  (라이프 테마 = 연한 배경 + 진한 글자, 다크 테마 = 진한 배경 + 밝은 글자)
"""
import pandas as pd

BUY = "🟢 매수"
# 연구 기준(나스닥100) 통과를 뜻하는 매수 변형. 단계는 BUY와 같게 다룬다.
BUY_RESEARCH = "🟢 매수(연구)"
WATCH = "🟡 관심"
NEUTRAL = "⚪ 관망"
SELL = "🔴 매도"
STAGES = (BUY, WATCH, NEUTRAL, SELL)
# 배지 단계 → 그 단계로 세는 표기들(필터·색·집계가 함께 본다).
STAGE_MEMBERS = {BUY: (BUY, BUY_RESEARCH), WATCH: (WATCH,), NEUTRAL: (NEUTRAL,), SELL: (SELL,)}
FILTER_OPTIONS = ("전체",) + STAGES

BADGE_COLUMN = "매매 판단"
DETAIL_COLUMN = "매매 판단 상세"

# 원문 신호 → 배지 단계. 원문 표기는 engine.py / trade_plan.py / risk_guard.py /
# app.py(시세 교차검증)에서 실제로 만들어지는 값만 적는다.
SIGNAL_STAGE = {
    # 🟢 매수: 지금 매수 쪽으로 판단된 후보 (수급 확인 여부와 무관)
    "강한 매수 검토": BUY,
    "매수 검토": BUY,
    "기술매수 후보·수급 미확인": BUY,
    "연구용 매수 후보·실거래 미승인": BUY,
    # 🟡 관심: 상승 신호지만 목표가·손익비·위험 게이트를 기다리는 상태
    "상승 신호·매수 유보": WATCH,
    "기술상승·매수 유보(수급 미확인)": WATCH,
    "위험관리·매수 유보": WATCH,
    "연구용 후보·위험조건 미충족": WATCH,
    "과열·추격 주의": WATCH,
    # ⚪ 관망: 추세·시세 확인 전 대기, 판단 유보
    "매수 보류": NEUTRAL,
    "중장기 추세 미확인·매수 유보": NEUTRAL,
    "시세 미검증·매수 보류": NEUTRAL,
    "종가 차이 큼·매수 보류": NEUTRAL,
    "관찰": NEUTRAL,
    "관찰·수급 미확인": NEUTRAL,
    "데이터 부족": NEUTRAL,
    # 🔴 매도: 명확한 하락·축소 신호
    "축소·매도 검토": SELL,
    "하락 추세·매수 보류": SELL,
}

# (배지 배경, 배지 글자) / (행 배경)
_PALETTE = {
    BUY: {"light": ("#bbf7d0", "#14532d", "#f0fdf4"),
          "dark": ("#166534", "#dcfce7", "#10281a")},
    WATCH: {"light": ("#fde68a", "#713f12", "#fefce8"),
            "dark": ("#854d0e", "#fef3c7", "#2a2410")},
    NEUTRAL: {"light": ("#e2e8f0", "#334155", "#f8fafc"),
              "dark": ("#334155", "#e2e8f0", "#171b22")},
    SELL: {"light": ("#fecaca", "#7f1d1d", "#fef2f2"),
           "dark": ("#991b1b", "#fee2e2", "#2a1518")},
}
_THEME = {True: "dark", False: "light"}


def _text(signal):
    """NaN/None/숫자를 안전한 문자열로."""
    if signal is None:
        return ""
    try:
        if pd.isna(signal):
            return ""
    except (TypeError, ValueError):
        pass
    return str(signal).strip()


def stage_of(signal):
    """원문 신호를 4단계 중 하나로. 모르는 새 표기는 매수·매도로 보이지 않게 관망."""
    text = _text(signal)
    if text in STAGES:
        return text
    if text == BUY_RESEARCH:
        return BUY
    if text in SIGNAL_STAGE:
        return SIGNAL_STAGE[text]
    if "매도" in text or "하락" in text:
        return SELL
    if "매수 검토" in text or "매수 후보" in text:
        return BUY
    if "유보" in text or "관심" in text:
        return WATCH
    return NEUTRAL


def badge_frame(frame, column=BADGE_COLUMN, detail_column=DETAIL_COLUMN):
    """표 사본의 `매매 판단`을 배지로 바꾸고, 바로 뒤에 원문 상세 열을 넣는다.

    원본 frame은 건드리지 않는다(CSV·세션·감사는 원문 유지).
    """
    view = frame.copy()
    if column not in view.columns:
        return view
    raw = view[column].map(_text)
    position = list(view.columns).index(column) + 1
    if detail_column in view.columns:
        view[detail_column] = raw
    else:
        view.insert(position, detail_column, raw)
    view[column] = raw.map(stage_of)
    return view


def detail_first(columns):
    """원문 상세 열을 상세 열 맨 앞으로 보낸다(배지 바로 뒤에서 이어지게)."""
    return ([DETAIL_COLUMN] if DETAIL_COLUMN in columns else [])+[
        col for col in columns if col != DETAIL_COLUMN]


def stage_counts(signals):
    """단계별 개수(항상 4단계 모두 포함)."""
    counts = {stage: 0 for stage in STAGES}
    for stage in pd.Series(signals).map(stage_of):
        counts[stage] += 1
    return counts


def filter_stage(frame, stage, column=BADGE_COLUMN):
    """`전체`면 그대로, 아니면 해당 배지 단계 행만(🟢 매수는 매수(연구)도 포함)."""
    if stage not in STAGES or column not in frame.columns:
        return frame
    return frame[frame[column].map(stage_of) == stage]


def badge_css(label, dark=False):
    background, color, _ = _PALETTE[stage_of(label)][_THEME[bool(dark)]]
    return (f"background-color:{background};color:{color};"
            "font-weight:700;text-align:center")


def row_css(label, dark=False):
    _, _, background = _PALETTE[stage_of(label)][_THEME[bool(dark)]]
    return f"background-color:{background}"


def style_badges(styler, frame, column=BADGE_COLUMN, dark=False):
    """배지 열은 진하게, 나머지 행은 은은하게 같은 색으로 칠한 Styler를 돌려준다."""
    if column not in frame.columns:
        return styler
    labels = frame[column]
    others = [c for c in frame.columns if c != column]
    if others:
        styler = styler.apply(
            lambda values: [row_css(label, dark) for label in labels.loc[values.index]],
            axis=0, subset=others)
    badge = lambda value: badge_css(value, dark)  # noqa: E731
    if hasattr(styler, "map"):
        return styler.map(badge, subset=[column])
    return styler.applymap(badge, subset=[column])
