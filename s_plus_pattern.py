"""S+ 정예 패턴 4조건 — 감사 `elite_filter_audit.elite_flags`의 라이브 판.

정본 정의는 `elite_filter_audit.py`다(값을 바꾸면 그쪽이 기준이고, 여기 값이
어긋나면 `tests/test_elite_badge.py::test_live_s_plus_matches_audit_definition`이 실패한다).

    elite_plus(S+) = 종가가 60거래일 최고가 대비 -3% 이내
                   · 거래량이 직전 20거래일 평균의 2.0배 이상
                   · 기관 5거래일 순매수 > 0 (거래대금 대비)
                   · RSI(14) 50~68
    (모든 등급에는 감사 `stage_accepts`가 시장국면 RISK_OFF 아님(B)을 먼저 요구한다)

라이브 스크립트(`live_screen.py`)가 감사 모듈 전체(무거운 의존성)를 불러오지 않고 같은
규칙을 쓰도록 수치·계산만 옮겨 두었다. 결측(NaN)은 감사와 같이 '미달'로 본다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NEAR_HIGH_MAX_PCT = -3.0
VOLUME_RATIO_MIN = 1.2
VOLUME_RATIO_STRONG = 2.0
RSI_MIN = 50.0
RSI_MAX = 68.0

# (키, 화면 문장) — 실패 사유를 종목별로 짚어 주기 위한 순서.
CONDITIONS = (
    ("near_high", "60일 고점 -3% 이내"),
    ("volume_strong", "거래량 20일평균 2.0배"),
    ("inst_buy", "기관 5일 순매수>0"),
    ("rsi_band", "RSI 50~68"),
)
RULE_TEXT = " · ".join(text for _key, text in CONDITIONS)
MISSING_TEXT = "S+ 판정 자료 없음"


def _finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return number if np.isfinite(number) else float("nan")


def measure(*, dist_from_60d_high_pct=None, volume_ratio=None,
            inst_5d_to_turnover=None, rsi=None):
    """신호일 수치 4개 → S+ 조건별 통과 여부와 종합 판정."""
    near = _finite(dist_from_60d_high_pct)
    volume = _finite(volume_ratio)
    inst = _finite(inst_5d_to_turnover)
    rsi_value = _finite(rsi)
    raw = {"near_high": near, "volume_strong": volume,
           "inst_buy": inst, "rsi_band": rsi_value}
    checks = {
        "near_high": bool(np.isfinite(near) and near >= NEAR_HIGH_MAX_PCT),
        "volume_strong": bool(np.isfinite(volume) and volume >= VOLUME_RATIO_STRONG),
        "inst_buy": bool(np.isfinite(inst) and inst > 0),
        "rsi_band": bool(np.isfinite(rsi_value) and RSI_MIN <= rsi_value <= RSI_MAX),
    }
    return {"dist_from_60d_high_pct": None if not np.isfinite(near) else round(near, 2),
            "volume_ratio": None if not np.isfinite(volume) else round(volume, 4),
            "inst_5d_to_turnover": None if not np.isfinite(inst) else round(inst, 10),
            "rsi": None if not np.isfinite(rsi_value) else round(rsi_value, 2),
            **checks,
            "s_plus": all(checks.values()),
            "missing": [key for key, value in raw.items() if not np.isfinite(value)]}


def flow_inst_5d(flow_frame, close, volume, signal_date):
    """신호일까지 기관 5거래일 순매수 합계 ÷ 일평균 거래대금 (`elite_filter_audit.flow_features`와 같다).

    수급 원천이 없거나(미국·ETF) 신호일 봉이 없으면 NaN — 0으로 채우지 않는다.
    """
    if flow_frame is None or getattr(flow_frame, "empty", True):
        return float("nan")
    signal = pd.Timestamp(signal_date).normalize()
    index = pd.DatetimeIndex(pd.to_datetime(flow_frame.index)).normalize()
    if signal not in index:
        return float("nan")
    close_values = pd.to_numeric(close, errors="coerce").reindex(index)
    volume_values = pd.to_numeric(volume, errors="coerce").reindex(index)
    turnover = (close_values * volume_values).replace([np.inf, -np.inf], np.nan)
    institution = pd.to_numeric(flow_frame.get("institution_net_shares"), errors="coerce")
    window = max(1, index.get_loc(signal))
    start = max(0, window - 4)
    if window - start + 1 < 3:
        return float("nan")
    turn = float(turnover.iloc[start:window + 1].mean())
    if not np.isfinite(turn) or turn <= 0:
        return float("nan")
    total = float(institution.iloc[start:window + 1].sum())
    if not np.isfinite(total):
        return float("nan")
    return total / turn


def measure_frame(frame, index, flow_frame=None):
    """지표가 계산된 일봉(`engine.compute` 결과)의 한 행에서 S+ 4조건을 잰다.

    `frame`은 Close·Volume·RSI 열을 가진 일봉, `index`는 신호일 위치, `flow_frame`은
    네이버 외국인·기관 수급 시계열(없으면 기관 조건은 결측).
    """
    index = int(index)
    if index < 0:                      # 음수 위치도 받아 준다(과거 봉 확인용).
        index += len(frame)
    close = pd.to_numeric(frame["Close"], errors="coerce")
    volume = pd.to_numeric(frame["Volume"], errors="coerce")
    price = float(close.iloc[index])
    high60 = float(close.iloc[max(0, index - 60):index + 1].max())
    today = float(volume.iloc[index])
    vol20 = float(volume.iloc[max(0, index - 20):index].mean()) if index > 0 else float("nan")
    rsi = _finite(frame["RSI"].iloc[index]) if "RSI" in frame.columns else float("nan")
    return measure(dist_from_60d_high_pct=(100 * (price / high60 - 1)) if high60 else float("nan"),
                   volume_ratio=(today / vol20) if np.isfinite(vol20) and vol20 > 0 else float("nan"),
                   inst_5d_to_turnover=flow_inst_5d(flow_frame, close, volume,
                                                    pd.Timestamp(frame.index[index])),
                   rsi=rsi)


def failed_text(elite):
    """화면용 실패 조건 문장. `elite`가 없으면 자료 없음."""
    if not isinstance(elite, dict):
        return MISSING_TEXT
    missing = set(elite.get("missing") or [])
    failed = [text for key, text in CONDITIONS
              if elite.get(key) is False or key in missing]
    if not failed:
        return ""
    return "S+ 조건 미달(" + " · ".join(failed) + ")"
