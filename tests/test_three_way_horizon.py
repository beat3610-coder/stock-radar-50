"""Pre-declared three-way label horizon (PR #30) — wiring and dashboard behaviour."""
import copy

import expanded_direction_audit as E
import direction3_dashboard as dd

from test_direction3_dashboard import _audit, _calibration, _period


def test_declared_horizon_is_inside_the_evaluated_grid():
    for cohort, horizon in E.THREE_WAY_HORIZON_DECLARED.items():
        assert cohort in ("KOSPI", "KOSDAQ", "US")
        assert int(horizon) in E.HORIZONS
    assert E.THREE_WAY_HORIZON_DECLARED.get("KOSPI") == 10
    assert "pre-declared" in E.THREE_WAY_HORIZON_RULE.lower()


def test_declared_horizon_carries_its_own_development_calibration_into_the_summary():
    audit = _audit()
    declared_calibration = _calibration(temperature=1.5312, prediction_scale=0.4,
                                        prediction_scale_selection={
                                            "status": "DEVELOPMENT_OOF_BRIER_SCALE",
                                            "adopted": True, "best_candidate_scale": 0.4,
                                            "development_brier_gain": 0.0021,
                                            "at_grid_boundary": False})
    audit["direction3"]["KOSPI"]["three_way_horizon"] = {
        "declared_horizon": 10,
        "horizon_selected_by_development_ic": 20,
        "model": "band_regression",
        "calibration": declared_calibration,
        "period_metrics": {"diagnostic": {"accuracy_pct": 45.2}},
        "selection_rule": E.THREE_WAY_HORIZON_RULE,
    }
    summary = dd.build_summary(audit)
    kospi = summary["cohorts"]["KOSPI"]
    assert kospi["label_horizon"] == 10
    assert kospi["horizon_selected_by_development_ic"] == 20
    assert kospi["calibration"]["temperature"] == 1.5312
    assert kospi["calibration"]["prediction_scale"]["value"] == 0.4
    assert any("h=10거래일" in note and "h=20" in note for note in summary["notes"])


def test_kosdaq_keeps_the_development_selected_horizon_when_nothing_is_declared():
    summary = dd.build_summary(_audit())
    kosdaq = summary["cohorts"]["KOSDAQ"]
    assert kosdaq["label_horizon"] is None
    assert kosdaq["horizon_source"] == "개발 구간 IC 선택"
    assert kosdaq["calibration"]["temperature"] == 2.0955
    assert not any("h=10거래일" in note for note in summary["notes"])


def test_declared_horizon_block_does_not_rewrite_the_measured_periods():
    audit = _audit()
    audit["direction3"]["KOSPI"]["three_way_horizon"] = {
        "declared_horizon": 10,
        "horizon_selected_by_development_ic": 20,
        "calibration": _calibration(temperature=1.5),
        "period_metrics": {},
    }
    summary = dd.build_summary(copy.deepcopy(audit))
    assert summary["cohorts"]["KOSPI"]["periods"]["diagnostic"]["accuracy_pct"] == 37.02


def test_comparison_horizons_are_built_but_never_selected():
    for cohort, horizons in E.THREE_WAY_COMPARISON_HORIZONS.items():
        assert cohort in ("KOSPI", "KOSDAQ", "US")
        for h in horizons:
            assert int(h) in E._row_horizons()
            assert int(h) not in set(E.HORIZONS)
    assert E.THREE_WAY_COMPARISON_HORIZONS.get("KOSPI") == (15,)
    assert "evidence, not a selection" in E.THREE_WAY_COMPARISON_RULE
