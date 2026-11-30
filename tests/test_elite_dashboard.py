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
                        },
                        "recent_signal": {"status": "EVALUATED", "display": "이 신호는 승률 55.1%"},
                    },
                    "coverage": {"loaded": 100, "requested": 100, "candidate_rows_n": 2000},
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


if __name__ == "__main__":
    unittest.main()
