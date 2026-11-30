"""최신 3방향 모델(63종목 감사)의 실제 수치를 앱이 읽을 수 있는 요약으로 만든다.

전체 감사 보고서(`data/audit-63-latest.json`)는 7MB를 넘고 CI 아티팩트로만 존재한다.
이 모듈은 화면에 필요한 값만 추려 `data/direction3-audit-latest.json`(수십 KB)으로
남기고, `app.py`가 그 요약을 읽게 한다.

여기 담기는 값은 63종목 감사에서 실제로 측정된 결정 단계의 수치다.
  - 확률·결정: `direction3_three_way`의 구간별 헤드라인(최종 결정)과 단계별
    (게이트 전 → 국면 게이트 → 기저율 게이트) 정확도·Brier·클래스 지표·예측 분포
  - 게이트 설정: `direction3[{cohort}].calibration_by_universe['63_audit_symbols']`의
    축소배율(PR #26)·국면 게이트(PR #21)·기저율 게이트(PR #27) 상태
시간당 진화하는 롤링 모델(`data/direction3-rolling-latest.json`)은 별도 모델이며
이 요약에 섞지 않는다.

값은 자르지 않고 그대로 옮기며, 없는 필드는 추정하지 않고 None으로 남긴다.

사용법:
  python direction3_dashboard.py data/audit-63-latest.json \
      --run-id 46330132376 --head 01d6de4 --branch main
  python direction3_dashboard.py --status    # 커밋된 요약의 기준 시각·경과일 확인
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_SUMMARY_PATH = Path("data/direction3-audit-latest.json")
DEFAULT_AUDIT_PATH = Path("data/audit-63-latest.json")
SCHEMA_VERSION = 1
STALE_AFTER_DAYS = 14

COHORT_LABELS = {"KOSPI": "코스피", "KOSDAQ": "코스닥"}
PERIODS = ("development", "validation", "diagnostic")
PERIOD_LABELS = {"development": "개발", "validation": "검증", "diagnostic": "진단"}
CLASS_LABELS = {"UP": "상승", "SIDEWAYS": "횡보", "DOWN": "하락"}

# 어떤 병합이 이 수치를 움직였는지 화면에서 바로 보이도록 붙이는 이름.
GATE_LABELS = {
    "regime_gate": "PR #21 국면·추세 게이트",
    "prediction_scale": "PR #26 예측 축소배율",
    "down_timing_gate": "PR #27 인과적 실현 기저율 DOWN 게이트",
    "causal_drift": "PR #29 인과적 절편 재정박(드리프트)",
}
GATE_OFF_LABELS = {
    "COHORT_NOT_ENABLED": "이 코호트에는 적용하지 않음",
    "NO_DEVELOPMENT_SUPPORT": "개발 구간에서 이득 없음 → 자동 거부",
    "NO_DEVELOPMENT_GAIN_UNDER_GUARDS": "개발 구간 가드 미통과 → 자동 거부",
    "NOT_FITTED_FOR_MODEL_SELECTION": "모델 선택 단계라 적합하지 않음",
}


def _now_utc():
    return datetime.now(timezone.utc)


def _round(value, digits=4):
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return round(float(value), digits)
    return value


def _int_if_integral(value):
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _class_metrics(source):
    out = {}
    for label, item in (source or {}).items():
        if not isinstance(item, dict):
            continue
        out[label] = {"precision_pct": _round(item.get("precision_pct")),
                      "recall_pct": _round(item.get("recall_pct")),
                      "f1_pct": _round(item.get("f1_pct")),
                      "predicted": _int_if_integral(item.get("predicted")),
                      "actual": _int_if_integral(item.get("actual")),
                      "correct": _int_if_integral(item.get("correct"))}
    return out


def _decision_block(source):
    """결정 단계 하나의 정확도와 예측 분포. 없는 값은 None."""
    if not isinstance(source, dict) or not source:
        return None
    return {
        "accuracy_pct": _round(source.get("accuracy_pct")),
        "accuracy_delta_vs_majority_pp": _round(source.get("accuracy_delta_vs_majority_pp")),
        "predicted_share_pct": {k: _round(v) for k, v in
                                (source.get("predicted_share_pct") or {}).items()},
        "predicted_counts": source.get("predicted_counts"),
        "class_metrics": _class_metrics(source.get("class_metrics")),
    }


def _period_block(row):
    """구간 하나(개발/검증/진단)의 헤드라인과 단계별 기여도."""
    if not isinstance(row, dict) or not row:
        return None
    gate = row.get("down_timing_gate") or {}
    return {
        "evaluation_rows_n": _int_if_integral(row.get("evaluation_rows_n")),
        "accuracy_pct": _round(row.get("accuracy_pct")),
        "majority_class_baseline_accuracy_pct": _round(
            row.get("majority_class_baseline_accuracy_pct")),
        "accuracy_delta_vs_majority_pp": _round(row.get("accuracy_delta_vs_majority_pp")),
        "accuracy_standard_error_pp": _round(row.get("accuracy_standard_error_pp")),
        "multiclass_brier": _round(row.get("multiclass_brier")),
        "prior_brier": _round(row.get("prior_brier")),
        "decision_collapse_status": row.get("decision_collapse_status"),
        "predicted_share_pct": {k: _round(v) for k, v in
                                (row.get("predicted_share_pct") or {}).items()},
        "class_metrics": _class_metrics(row.get("class_metrics")),
        "stages": {
            "ungated": _decision_block(row.get("ungated_decision")),
            "regime_gate": _decision_block(row.get("regime_gate_decision")),
            "down_timing_gate": _decision_block(row.get("down_timing_decision")),
        },
        "stage_deltas_pp": {
            "regime_gate_minus_ungated": _round(row.get("accuracy_gate_minus_ungated_pp")),
            "down_timing_minus_prior_stage": _round(
                row.get("accuracy_down_timing_minus_prior_stage_pp")),
        },
        "regime_gate_overrides_n": _int_if_integral(row.get("regime_gate_overrides_n")),
        "regime_gate_activated_n": _int_if_integral(row.get("regime_gate_activated_n")),
        "down_timing_gate": {
            "mode": gate.get("mode"),
            "reason": gate.get("reason"),
            "fired_n": _int_if_integral(gate.get("fired_n")),
            "fired_share_pct": _round(gate.get("fired_share_pct")),
            "target_share_cap": gate.get("target_share_cap"),
            "min_base_rate": gate.get("min_base_rate"),
            "reference_half_life_days": gate.get("reference_half_life_days"),
        } if gate else None,
    }


def _gate_config(calibration):
    """코호트에 실제로 걸린 게이트 설정(적합은 개발 구간에서만)."""
    calibration = calibration or {}
    scale_selection = calibration.get("prediction_scale_selection") or {}
    regime = calibration.get("regime_gate") or {}
    down = calibration.get("down_timing_gate") or {}
    drift = calibration.get("causal_drift") or {}
    return {
        "temperature": _round(calibration.get("temperature")),
        "decision_tau": _round(calibration.get("decision_tau")),
        "decision_rule": calibration.get("decision_rule"),
        "prediction_scale": {
            "adopted": bool(scale_selection.get("adopted"))
                       and calibration.get("prediction_scale") is not None,
            "value": _round(calibration.get("prediction_scale")),
            "best_candidate_scale": _round(scale_selection.get("best_candidate_scale")),
            "development_brier_gain": _round(scale_selection.get("development_brier_gain")),
            "at_grid_boundary": scale_selection.get("at_grid_boundary"),
            "status": scale_selection.get("status"),
            "source": GATE_LABELS["prediction_scale"],
        },
        "regime_gate": {
            "mode": regime.get("mode"),
            "reason": regime.get("reason"),
            "reason_text": GATE_OFF_LABELS.get(regime.get("reason")),
            "thresholds": {k: regime.get(k) for k in
                           ("state", "ma200_gap_max_pct", "drawdown_120_min_pct",
                            "index_return_20d_max_pct", "target")
                           if regime.get(k) is not None},
            "development_accuracy_gain_pp": _round(regime.get("development_accuracy_gain_pp")),
            "source": GATE_LABELS["regime_gate"],
        },
        "down_timing_gate": {
            "mode": down.get("mode"),
            "reason": down.get("reason"),
            "reason_text": GATE_OFF_LABELS.get(down.get("reason")),
            "target_share_cap": down.get("target_share_cap"),
            "min_base_rate": down.get("min_base_rate"),
            "reference_half_life_days": down.get("reference_half_life_days"),
            "base_rate_half_life_days": down.get("base_rate_half_life_days"),
            "development_accuracy_gain_pp": _round(down.get("development_accuracy_gain_pp")),
            "source": GATE_LABELS["down_timing_gate"],
        },
        "causal_drift": {
            "mode": drift.get("mode"),
            "reason": drift.get("reason"),
            "reason_text": GATE_OFF_LABELS.get(drift.get("reason")),
            "window_days": drift.get("window_days"),
            "half_life_days": drift.get("half_life_days"),
            "development_accuracy_delta_pp": _round(drift.get("development_accuracy_delta_pp")),
            "development_brier_delta": _round(drift.get("development_brier_delta"), 5),
            "source": GATE_LABELS["causal_drift"],
        },
    }


def build_summary(audit, *, source=None, generated_utc=None):
    """감사 보고서에서 3방향 모델 화면용 요약을 만든다.

    원본 값은 그대로 옮기고 없는 값은 None으로 둔다. 계산·추정·보정은 하지 않는다.
    """
    if not isinstance(audit, dict):
        raise ValueError("감사 보고서가 JSON 객체가 아닙니다")
    three_way = audit.get("direction3_three_way") or {}
    direction3 = audit.get("direction3") or {}
    if not three_way:
        raise ValueError("감사 보고서에 direction3_three_way가 없습니다")
    summary = {
        "schema_version": SCHEMA_VERSION,
        "kind": "direction3_latest_model_audit",
        "generated_utc": generated_utc or _now_utc().isoformat(),
        "research_only": True,
        "live_approved": False,
        "source": {
            "report_created_utc": audit.get("created_utc"),
            "report_status": audit.get("status"),
            "sample_start": audit.get("sample_start"),
            "windows": audit.get("windows"),
            "benchmark": "63종목 감사(코스피 30 · 코스닥 30 · TIGER ETF 2 · SOXL 1)",
            **(source or {}),
        },
        "model": {
            "probability_mapping": ((direction3.get("KOSPI") or {})
                                    .get("calibration_by_universe", {})
                                    .get("63_audit_symbols", {})
                                    .get("probability_mapping")),
            "direction3_role": audit.get("direction3_role"),
            "note": ("3방향 모델은 진단 전용입니다. 매수 판단(4단계 배지)은 B+D+E "
                     "정책 사다리에서만 나오며 이 모델이 바꾸지 않습니다."),
        },
        "cohorts": {},
    }
    for cohort, label in COHORT_LABELS.items():
        periods_source = three_way.get(cohort) or {}
        periods = {}
        for name in PERIODS:
            block = _period_block(periods_source.get(name))
            if block:
                periods[name] = block
        if not periods:
            continue
        cohort_direction3 = direction3.get(cohort) or {}
        declared = cohort_direction3.get("three_way_horizon") or {}
        # A pre-declared 3-way label horizon carries its own development-fitted
        # calibration; when it is present it is the model those periods came from.
        calibration = (declared.get("calibration")
                       or ((cohort_direction3.get("calibration_by_universe") or {})
                           .get("63_audit_symbols") or {}))
        summary["cohorts"][cohort] = {
            "label": label,
            "calibration": _gate_config(calibration),
            "label_horizon": declared.get("declared_horizon"),
            "horizon_source": ("PR #30 사전 선언 지평" if declared.get("declared_horizon")
                               else "개발 구간 IC 선택"),
            "horizon_selected_by_development_ic": declared.get("horizon_selected_by_development_ic"),
            "periods": periods,
        }
    if not summary["cohorts"]:
        raise ValueError("감사 보고서에서 코스피·코스닥 3방향 구간을 찾지 못했습니다")
    summary["notes"] = _notes(summary)
    return summary


def _notes(summary):
    """화면에 함께 보여야 하는 한계. 데이터에서 직접 확인된 것만 적는다."""
    notes = []
    for cohort, block in (summary.get("cohorts") or {}).items():
        label = block.get("label") or cohort
        diagnostic = (block.get("periods") or {}).get("diagnostic") or {}
        delta = diagnostic.get("accuracy_delta_vs_majority_pp")
        if delta is not None and delta < 0:
            notes.append(f"{label} 진단 구간 정확도는 최빈 클래스 기준선보다 "
                         f"{abs(delta):.2f}%p 낮습니다. 방향 예측 우위가 아직 없습니다.")
        down = ((diagnostic.get("class_metrics") or {}).get("DOWN") or {})
        if down.get("predicted") == 0:
            notes.append(f"{label} 진단 구간에서 하락(DOWN)을 한 번도 예측하지 않았습니다.")
        gate = block.get("calibration") or {}
        if (gate.get("down_timing_gate") or {}).get("mode") == "none" and \
                (gate.get("down_timing_gate") or {}).get("reason"):
            notes.append(f"{label} 기저율 게이트는 {gate['down_timing_gate']['reason_text'] or gate['down_timing_gate']['reason']}.")
        scale = gate.get("prediction_scale") or {}
        if scale.get("adopted") and scale.get("at_grid_boundary"):
            notes.append(f"{label} 축소배율({scale.get('value')})은 격자 하한에 붙어 있습니다. "
                         "확률 자체의 수준 정보가 거의 없다는 뜻입니다.")
    for cohort, block in (summary.get("cohorts") or {}).items():
        horizon = block.get("label_horizon")
        if horizon is None:
            continue
        label = block.get("label") or cohort
        selected = block.get("horizon_selected_by_development_ic")
        extra = (f" (개발 IC가 고른 h={selected}과 다름)" if selected is not None
                 and int(selected) != int(horizon) else "")
        notes.append(f"{label} 3방향 정확도의 라벨 지평은 h={int(horizon)}거래일입니다{extra}. "
                     "지평이 다르면 라벨 구성비가 달라져 구간 간 절대 정확도를 직접 비교할 수 없고, "
                     "최빈 클래스 기준선과의 차이로 비교해야 합니다.")
    notes.append("개발·검증·진단 구간은 이미 여러 차례 열람한 과거 자료입니다. "
                 "독립 미래 검증이나 실전 승인 근거가 아닙니다.")
    return notes


def headline(summary):
    """화면 제목 한 줄: 코스피·코스닥 진단 구간 정확도와 그 수치를 만든 게이트."""
    if not summary:
        return None
    parts = []
    for cohort in COHORT_LABELS:
        diagnostic = (((summary.get("cohorts") or {}).get(cohort) or {})
                      .get("periods", {}).get("diagnostic") or {})
        accuracy = diagnostic.get("accuracy_pct")
        if accuracy is None:
            continue
        deltas = diagnostic.get("stage_deltas_pp") or {}
        label = COHORT_LABELS[cohort]
        shown = f"{label} 진단 {accuracy:.2f}%"
        down = deltas.get("down_timing_minus_prior_stage")
        regime = deltas.get("regime_gate_minus_ungated")
        if down:
            shown += f"(기저율 게이트 {down:+.2f}%p)"
        elif regime:
            shown += f"(국면 게이트 {regime:+.2f}%p)"
        parts.append(shown)
    return " · ".join(parts) if parts else None


def summary_age_days(summary, now=None):
    stamp = (summary or {}).get("source", {}).get("report_created_utc")
    if not stamp:
        return None
    try:
        created = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
    except ValueError:
        return None
    if created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    return ((now or _now_utc()) - created).total_seconds() / 86400.0


def load_summary(path=DEFAULT_SUMMARY_PATH):
    path = Path(path)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def write_summary(summary, path=DEFAULT_SUMMARY_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def _report_label(path):
    """저장소 경로는 그대로, 저장소 밖(CI 아티팩트) 경로는 파일명만 남긴다."""
    path = Path(path)
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except Exception:
        return "audit-63 artifact: " + path.name


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="최신 3방향 모델(63종목 감사) 요약(data/direction3-audit-latest.json) 생성")
    parser.add_argument("audit", nargs="?", default=str(DEFAULT_AUDIT_PATH),
                        help="감사 보고서 경로 (기본 data/audit-63-latest.json)")
    parser.add_argument("--out", default=str(DEFAULT_SUMMARY_PATH))
    parser.add_argument("--run-id", default=None, help="감사를 만든 GitHub Actions run id")
    parser.add_argument("--head", default=None, help="감사를 만든 커밋 SHA")
    parser.add_argument("--branch", default=None)
    parser.add_argument("--status", action="store_true",
                        help="커밋된 요약의 기준 시각·경과일만 확인")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.status:
        summary = load_summary(args.out)
        if not summary:
            print("요약 파일 없음: " + str(args.out))
            return 1
        age = summary_age_days(summary)
        print(json.dumps({
            "generated_utc": summary.get("generated_utc"),
            "report_created_utc": (summary.get("source") or {}).get("report_created_utc"),
            "age_days": round(age, 2) if age is not None else None,
            "stale": bool(age is not None and age > STALE_AFTER_DAYS),
            "headline": headline(summary),
        }, ensure_ascii=False))
        return 0
    path = Path(args.audit)
    if not path.exists():
        raise SystemExit("감사 보고서를 찾을 수 없습니다: " + str(path))
    audit = json.loads(path.read_text(encoding="utf-8"))
    source = {"audit_report": _report_label(path), "run_id": args.run_id,
              "head": args.head, "branch": args.branch}
    summary = build_summary(audit, source=source)
    out = write_summary(summary, args.out)
    print("WROTE " + str(out) + " " + str(headline(summary)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
