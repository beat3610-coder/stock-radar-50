"""종가 교차검증(`quote_check`) 결과를 매매 판단·배지·today_signals에 일관되게 반영한다.

기존 2단계 정책을 한 곳에서만 결정한다.
- status == "agree" (0.5% 이내)                              → 통과.
- status == "mismatch", difference_pct > 2.0                 → 매수 판단 유보("종가 차이 큼·매수 보류").
- status == "mismatch", 0.5% < difference_pct <= 2.0         → 경고만 남기고 원신호 유지(참고).
- status가 "agree"/"mismatch"가 아님(unverified 등)           → 매수 판단 유보("시세 미검증·매수 보류").
- mismatch인데 차이 %를 확인할 수 없음                       → 확인 불가를 이유로 유보(안전 기본값).

유보는 매수로 올라갈 수 있는 원신호(BUY_SIGNALS)에만 적용한다. 매도·관망·유보 표기는 건드리지 않는다.
"""
from __future__ import annotations

WARN_DIFF_PCT = 0.5
HOLD_DIFF_PCT = 2.0
MISMATCH_HOLD_SIGNAL = "종가 차이 큼·매수 보류"
UNVERIFIED_HOLD_SIGNAL = "시세 미검증·매수 보류"
AGREE_LABEL = "보조 시세 일치(공식값 미검증)"
WARN_LABEL = "종가 소폭 차이·참고"
HOLD_LABEL = MISMATCH_HOLD_SIGNAL
UNVERIFIED_LABEL = "교차검증 불가"

# engine.evaluate()와 risk_guard가 만들어 낼 수 있는 매수 단계 원신호 전체.
# ("연구용 매수 후보·실거래 미승인"이 빠져 있어 🟢 매수가 그대로 남던 경로를 막는다.)
BUY_SIGNALS = (
    "강한 매수 검토",
    "매수 검토",
    "기술매수 후보·수급 미확인",
    "연구용 매수 후보·실거래 미승인",
)

PASS = "pass"
WARN = "warn"
HOLD = "hold"
UNVERIFIED = "unverified"


def difference_pct(qc):
    """교차검증 차이 %(유한한 숫자) 또는 None."""
    value = (qc or {}).get("difference_pct")
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if value != value or value in (float("inf"), float("-inf")):
        return None
    return value


def classify(qc):
    """quote_check → 'pass' | 'warn' | 'hold' | 'unverified'."""
    status = str((qc or {}).get("status") or "").strip().lower()
    if status == "agree":
        return PASS
    if status == "mismatch":
        diff = difference_pct(qc)
        if diff is None:
            return HOLD          # 차이를 확인할 수 없으면 유보
        return HOLD if diff > HOLD_DIFF_PCT else WARN
    return UNVERIFIED


def blocked(qc):
    """2% 초과 불일치 등으로 매수 판단·today_signals를 유보해야 하는가."""
    return classify(qc) == HOLD


def label(qc):
    """표의 '종가 교차검증' 열 문장."""
    return {PASS: AGREE_LABEL, WARN: WARN_LABEL, HOLD: HOLD_LABEL,
            UNVERIFIED: UNVERIFIED_LABEL}[classify(qc)]


def hold_signal(qc):
    """유보 대상이면 그 사유를 담은 원신호 문장, 아니면 None."""
    gate = classify(qc)
    if gate == HOLD:
        return MISMATCH_HOLD_SIGNAL
    if gate == UNVERIFIED:
        return UNVERIFIED_HOLD_SIGNAL
    return None


def apply_to_result(result, qc):
    """engine.evaluate() 결과 dict의 signal·entry_reason을 교차검증에 맞게 보정한다.

    - 2% 초과 불일치 / 미검증이면 매수 후보 신호를 보류 신호로 내리고 사유를 남긴다.
    - 2% 이하 불일치는 원신호를 유지하고 사유만 덧붙인다(0.5% 경고).
    - 이미 비매수 신호(관찰·매도·유보 등)는 그대로 둔다.
    """
    gate = classify(qc)
    if gate == PASS or not isinstance(result, dict):
        return result
    reason = str((qc or {}).get("reason") or "").strip()
    if not reason:
        reason = {"hold": "보조 시세 불일치", "warn": "보조 시세 소폭 불일치",
                  "unverified": "보조 시세 검증 실패"}[gate]
    held = hold_signal(qc)
    if held is not None and str(result.get("signal") or "").strip() in BUY_SIGNALS:
        result["signal"] = held
    existing = str(result.get("entry_reason") or "").strip()
    if reason not in existing:
        result["entry_reason"] = f"{existing} / {reason}" if existing else reason
    return result
