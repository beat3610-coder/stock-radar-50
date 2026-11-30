import json

import pytest

import direction3_dashboard as dd


def _period(accuracy, *, baseline=40.0, down_predicted=0, down_recall=0.0,
            ungated=None, regime=None, down_timed=None, down_delta=0.0, regime_delta=0.0,
            gate_mode="base_rate_rank", gate_reason=None):
    row = {
        "evaluation_rows_n": 600,
        "accuracy_pct": accuracy,
        "majority_class_baseline_accuracy_pct": baseline,
        "accuracy_delta_vs_majority_pp": round(accuracy - baseline, 6),
        "accuracy_standard_error_pp": 1.9,
        "multiclass_brier": 0.6743,
        "prior_brier": 0.6559,
        "decision_collapse_status": "DISTRIBUTED",
        "predicted_share_pct": {"UP": 51.15, "DOWN": 10.29, "SIDEWAYS": 38.56},
        "class_metrics": {
            "UP": {"precision_pct": 31.53, "recall_pct": 56.14, "f1_pct": 40.38,
                   "predicted": 333, "actual": 187, "correct": 105},
            "DOWN": {"precision_pct": 73.13, "recall_pct": down_recall, "f1_pct": 28.9,
                     "predicted": down_predicted, "actual": 272, "correct": 49},
            "SIDEWAYS": {"precision_pct": 34.66, "recall_pct": 45.31, "f1_pct": 39.27,
                         "predicted": 251, "actual": 192, "correct": 87},
        },
        "ungated_decision": {"accuracy_pct": ungated if ungated is not None else accuracy},
        "regime_gate_decision": {"accuracy_pct": regime if regime is not None else accuracy},
        "down_timing_decision": {"accuracy_pct": down_timed if down_timed is not None else accuracy},
        "accuracy_gate_minus_ungated_pp": regime_delta,
        "accuracy_down_timing_minus_prior_stage_pp": down_delta,
        "regime_gate_overrides_n": 0,
        "regime_gate_activated_n": 0,
    }
    if gate_mode is not None:
        row["down_timing_gate"] = {"mode": gate_mode, "reason": gate_reason,
                                   "fired_n": 67, "fired_share_pct": 10.29,
                                   "target_share_cap": 0.4, "min_base_rate": 0.3,
                                   "reference_half_life_days": 120.0}
    return row


def _calibration(**overrides):
    calibration = {
        "temperature": 2.0955,
        "decision_tau": 0.6,
        "decision_rule": "argmax(p * (causal_prior / development_prior)**tau)",
        "probability_mapping": "P(DOWN/SIDEWAYS/UP) from band map, then temperature",
        "prediction_scale": 0.05,
        "prediction_scale_selection": {"status": "DEVELOPMENT_OOF_BRIER_SCALE", "adopted": True,
                                       "best_candidate_scale": 0.05,
                                       "development_brier_gain": 0.0067,
                                       "at_grid_boundary": True},
        "regime_gate": {"mode": "none", "reason": "COHORT_NOT_ENABLED",
                        "enabled_cohorts": ["KOSDAQ"]},
        "down_timing_gate": {"mode": "base_rate_rank", "target_share_cap": 0.4,
                             "min_base_rate": 0.3, "reference_half_life_days": 120.0,
                             "base_rate_half_life_days": 40.0,
                             "development_accuracy_gain_pp": -0.076},
    }
    calibration.update(overrides)
    return calibration


def _audit():
    """감사 보고서의 실제 구조를 줄인 표본. 값을 지어내지 않고 구조만 재현한다."""
    return {
        "created_utc": "2026-11-30T00:39:19+00:00",
        "status": "RESEARCH_ONLY_NOT_LIVE_APPROVED",
        "sample_start": "2016-01-01",
        "direction3_role": "diagnostic_only; all buy decisions come exclusively from the legacy policy ladder",
        "direction3_three_way": {
            "KOSPI": {
                "development": _period(38.5062, baseline=35.785, down_predicted=6432,
                                       down_recall=65.32, ungated=38.5823, regime=38.5823,
                                       down_timed=38.5062, down_delta=-0.0761),
                "validation": _period(55.0538, baseline=49.6774),
                "diagnostic": _period(37.02, baseline=41.7819, down_predicted=67, down_recall=18.01,
                                      ungated=30.722, regime=30.722, down_timed=37.02,
                                      down_delta=6.298),
            },
            "KOSDAQ": {
                "development": _period(37.7949, baseline=35.7295, regime_delta=0.5265,
                                       gate_mode="none", gate_reason="NO_DEVELOPMENT_SUPPORT"),
                "validation": _period(53.6264, baseline=51.6484, gate_mode="none",
                                      gate_reason="NO_DEVELOPMENT_SUPPORT"),
                "diagnostic": _period(34.2105, baseline=44.582, down_predicted=258, down_recall=39.24,
                                      ungated=27.5542, regime=34.2105, regime_delta=6.6563,
                                      gate_mode="none", gate_reason="NO_DEVELOPMENT_SUPPORT"),
            },
            "US": {"diagnostic": _period(30.0)},
        },
        "direction3": {
            "KOSPI": {"calibration_by_universe": {"63_audit_symbols": _calibration()}},
            "KOSDAQ": {"calibration_by_universe": {"63_audit_symbols": _calibration(
                prediction_scale=1.0,
                prediction_scale_selection={"status": "COHORT_NOT_ENABLED", "adopted": False},
                regime_gate={"mode": "trend_override", "state": "index",
                             "ma200_gap_max_pct": 2.0, "drawdown_120_min_pct": -16.0,
                             "index_return_20d_max_pct": 0.0, "target": "DOWN",
                             "development_accuracy_gain_pp": 0.5265},
                down_timing_gate={"mode": "none", "reason": "NO_DEVELOPMENT_SUPPORT"})},
            },
        },
    }


def test_build_summary_carries_measured_values_verbatim():
    summary = dd.build_summary(_audit(), source={"run_id": 123, "head": "abc"})
    kospi = summary["cohorts"]["KOSPI"]
    diagnostic = kospi["periods"]["diagnostic"]
    assert diagnostic["accuracy_pct"] == 37.02
    assert diagnostic["majority_class_baseline_accuracy_pct"] == 41.7819
    assert diagnostic["accuracy_delta_vs_majority_pp"] == -4.7619
    assert diagnostic["multiclass_brier"] == 0.6743
    assert diagnostic["predicted_share_pct"]["DOWN"] == 10.29
    assert diagnostic["class_metrics"]["DOWN"]["recall_pct"] == 18.01
    assert diagnostic["evaluation_rows_n"] == 600
    assert summary["source"]["run_id"] == 123
    assert summary["source"]["report_created_utc"] == "2026-11-30T00:39:19+00:00"


def test_build_summary_reports_stage_attribution():
    summary = dd.build_summary(_audit())
    diagnostic = summary["cohorts"]["KOSPI"]["periods"]["diagnostic"]
    assert diagnostic["stages"]["ungated"]["accuracy_pct"] == 30.722
    assert diagnostic["stages"]["down_timing_gate"]["accuracy_pct"] == 37.02
    assert diagnostic["stage_deltas_pp"]["down_timing_minus_prior_stage"] == 6.298
    kosdaq = summary["cohorts"]["KOSDAQ"]["periods"]["diagnostic"]
    assert kosdaq["stage_deltas_pp"]["regime_gate_minus_ungated"] == 6.6563
    assert kosdaq["down_timing_gate"]["mode"] == "none"


def test_gate_config_keeps_each_merged_gate_and_its_source():
    summary = dd.build_summary(_audit())
    kospi = summary["cohorts"]["KOSPI"]["calibration"]
    assert kospi["prediction_scale"]["adopted"] is True
    assert kospi["prediction_scale"]["value"] == 0.05
    assert kospi["prediction_scale"]["source"] == "PR #26 예측 축소배율"
    assert kospi["regime_gate"]["mode"] == "none"
    assert kospi["regime_gate"]["reason_text"] == "이 코호트에는 적용하지 않음"
    assert kospi["down_timing_gate"]["mode"] == "base_rate_rank"
    assert kospi["down_timing_gate"]["source"] == "PR #27 인과적 실현 기저율 DOWN 게이트"
    kosdaq = summary["cohorts"]["KOSDAQ"]["calibration"]
    assert kosdaq["regime_gate"]["mode"] == "trend_override"
    assert kosdaq["regime_gate"]["thresholds"]["ma200_gap_max_pct"] == 2.0
    assert kosdaq["down_timing_gate"]["reason_text"] == "개발 구간에서 이득 없음 → 자동 거부"


def test_missing_fields_are_none_not_invented():
    audit = _audit()
    del audit["direction3_three_way"]["KOSPI"]["validation"]["multiclass_brier"]
    audit["direction3"]["KOSPI"]["calibration_by_universe"]["63_audit_symbols"].pop(
        "prediction_scale")
    summary = dd.build_summary(audit)
    assert summary["cohorts"]["KOSPI"]["periods"]["validation"]["multiclass_brier"] is None
    scale = summary["cohorts"]["KOSPI"]["calibration"]["prediction_scale"]
    assert scale["adopted"] is False and scale["value"] is None


def test_only_korean_cohorts_are_summarised():
    summary = dd.build_summary(_audit())
    assert set(summary["cohorts"]) == {"KOSPI", "KOSDAQ"}


def test_notes_state_the_limits_found_in_the_data():
    notes = " ".join(dd.build_summary(_audit())["notes"])
    assert "최빈 클래스 기준선보다 4.76%p 낮습니다" in notes
    assert "격자 하한" in notes
    assert "자동 거부" in notes
    assert "독립 미래 검증" in notes


def test_notes_skip_when_down_is_predicted_in_diagnostic():
    audit = _audit()
    audit["direction3_three_way"]["KOSPI"]["diagnostic"]["class_metrics"]["DOWN"]["predicted"] = 0
    notes = " ".join(dd.build_summary(audit)["notes"])
    assert "하락(DOWN)을 한 번도 예측하지 않았습니다" in notes


def test_headline_names_the_gate_that_moved_the_number():
    text = dd.headline(dd.build_summary(_audit()))
    assert "코스피 진단 37.02%(기저율 게이트 +6.30%p)" in text
    assert "코스닥 진단 34.21%(국면 게이트 +6.66%p)" in text


def test_build_summary_refuses_a_report_without_three_way_results():
    with pytest.raises(ValueError):
        dd.build_summary({"created_utc": "2026-11-30T00:00:00+00:00"})


def test_summary_age_days_uses_the_audit_timestamp():
    summary = dd.build_summary(_audit())
    from datetime import datetime, timezone
    now = datetime(2026, 12, 1, 0, 39, 19, tzinfo=timezone.utc)
    assert dd.summary_age_days(summary, now=now) == pytest.approx(1.0)
    summary["source"]["report_created_utc"] = None
    assert dd.summary_age_days(summary) is None


def test_cli_writes_and_reads_back(tmp_path, capsys):
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(json.dumps(_audit()), encoding="utf-8")
    out = tmp_path / "direction3-audit-latest.json"
    assert dd.main([str(audit_path), "--out", str(out), "--run-id", "42"]) == 0
    assert out.exists()
    summary = dd.load_summary(out)
    assert summary["cohorts"]["KOSPI"]["periods"]["diagnostic"]["accuracy_pct"] == 37.02
    assert summary["source"]["run_id"] == "42"
    assert dd.main(["--status", "--out", str(out)]) == 0
    assert "코스피 진단 37.02%" in capsys.readouterr().out


def test_load_summary_returns_none_for_missing_or_broken_files(tmp_path):
    assert dd.load_summary(tmp_path / "nope.json") is None
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    assert dd.load_summary(broken) is None
