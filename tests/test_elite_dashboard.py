import unittest

import bde_dashboard as b


def _audit():
    return {
        "created_utc": "2026-11-30T09:00:00+00:00",
        "status": "RESEARCH_ONLY_NOT_LIVE_APPROVED",
        "policy_ladder": {"KOSPI": {}, "KOSDAQ": {}},
        "elite_filter": {
            "status": "RESEARCH_ONLY_NOT_LIVE_APPROVED",
            "rule": {"conditions": {"near_high": "60일 고점 -3% 이내"}},
            "honest_limits": ["survivorship bias"],
            "cohorts": {
                "KOSPI": {
                    "single_variant": {
                        "variant": "trend_breakout",
                        "stages": {"B": {"periods": {"development": {"trades": 206, "win_rate_pct": 44.7}}}},
                    },
                    "pooled_family": {
                        "variants": ["trend_breakout", "trend_pullback"],
                        "stages": {
                            "B": {"periods": {"development": {"trades": 1698, "win_rate_pct": 43.6}}},
                            "ELITE": {"periods": {"development": {"trades": 412, "win_rate_pct": 55.1},
                                                  "validation": {"trades": 38, "win_rate_pct": 63.2},
                                                  "diagnostic": {"trades": 3, "win_rate_pct": 33.3}}},
                            "ELITE-S+D": {"periods": {"development": {"trades": 84,
                                                                       "win_rate_pct": 56.0}}},
                            "ELITE-S+UPC": {"periods": {
                                "development": {"trades": 31, "win_rate_pct": 74.19,
                                                "mean_net_pct": 2.5, "profit_factor": 4.757},
                                "validation": {"trades": 5, "win_rate_pct": 80.0,
                                               "mean_net_pct": 3.0, "profit_factor": 8.749}}},
                        },
                        "recent_signal": {"status": "EVALUATED", "display": "이 신호는 승률 55.1%"},
                    },
                    "coverage": {"loaded": 100, "requested": 100, "candidate_rows_n": 2000},
                    "up_gate": {"status": "EVALUATED", "gate_min": 0.40, "horizon": 20,
                                "rows_n": 2185, "rows_with_probability_n": 1742,
                                "gate_available_from": "2018-01-05",
                                "accuracy": {"horizons": {"20": {"raw_accuracy": {
                                    "development": [37.06, 173945]}}}}},
                },
            },
        },
    }


class EliteSummaryTest(unittest.TestCase):
    def test_summary_keeps_audit_values(self):
        summary = b.build_summary(_audit())
        elite = summary["elite"]
        self.assertEqual(elite["status"], "RESEARCH_ONLY_NOT_LIVE_APPROVED")
        scopes = elite["cohorts"]["KOSPI"]["scopes"]
        stages = scopes["pooled_family"]["stages"]
        self.assertEqual(scopes["single_variant"]["stages"]["B"]["development"]["trades"], 206)
        self.assertEqual(stages["ELITE"]["development"]["win_rate_pct"], 55.1)
        self.assertEqual(stages["ELITE"]["validation"]["trades"], 38)
        self.assertEqual(stages["ELITE-S+D"]["development"]["win_rate_pct"], 56.0)
        self.assertIn("B", stages)
        self.assertEqual(elite["limits"], ["survivorship bias"])

    def test_missing_elite_block_is_safe(self):
        summary = b.build_summary({"policy_ladder": {}})
        self.assertEqual(summary["elite"]["status"], "NOT_EVALUATED")
        self.assertEqual(summary["elite"]["cohorts"], {})

    def test_failed_elite_block_is_reported(self):
        audit = _audit()
        audit["elite_filter"] = {"status": "FAILED", "error": "boom"}
        summary = b.build_summary(audit)
        self.assertEqual(summary["elite"]["status"], "FAILED")
        self.assertEqual(summary["elite"]["cohorts"], {})

    def test_up_gate_stages_and_headline_are_carried(self):
        elite = b.build_summary(_audit())["elite"]
        stages = elite["cohorts"]["KOSPI"]["scopes"]["pooled_family"]["stages"]
        self.assertIn("ELITE-S+UPC", stages)
        self.assertIn("ELITE-S+UP10", stages)
        self.assertEqual(stages["ELITE-S+UPC"]["development"]["win_rate_pct"], 74.19)
        gate = elite["cohorts"]["KOSPI"]["up_gate"]
        self.assertEqual(gate["status"], "EVALUATED")
        self.assertEqual(gate["gate_min"], 0.40)
        self.assertEqual(gate["rows_with_probability_n"], 1742)
        rows = b.up_gate_rows(elite)
        labels = {row["등급"] for row in rows}
        self.assertIn("ELITE-S+UPC", labels)
        upc = next(row for row in rows if row["등급"] == "ELITE-S+UPC")
        self.assertEqual(upc["5패턴 개발"], "74.19% (31건, PF 4.757)")
        self.assertIn("80.0%", upc["5패턴 검증"])
        headline = b.up_gate_headline(elite)
        self.assertIn("ELITE-S+UPC", headline)
        self.assertIn("74.19%", headline)
        self.assertIn("80.0%", headline)

    def test_up_gate_missing_is_safe(self):
        audit = _audit()
        audit["elite_filter"]["cohorts"]["KOSPI"].pop("up_gate")
        elite = b.build_summary(audit)["elite"]
        self.assertIsNone(elite["cohorts"]["KOSPI"]["up_gate"]["status"])
        self.assertEqual(elite["cohorts"]["KOSPI"]["up_gate"]["raw_accuracy_pct"]["development"], None)
        self.assertIn("ELITE-S+UPC", b.up_gate_headline(elite))


if __name__ == "__main__":
    unittest.main()
