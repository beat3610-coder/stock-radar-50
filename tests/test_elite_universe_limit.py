"""The elite audit's universe widening must not touch the shipped default."""
import unittest
from unittest.mock import patch

import elite_filter_audit as audit


class EliteUniverseLimitTests(unittest.TestCase):
    def _fake(self, market, limit, session=None):
        rows = [(f"{i:06d}", f"{market}{i}", "업종 확인 불가") for i in range(1, limit + 1)]
        return rows, f"fake {market} top-{limit}"

    def test_default_is_100_and_100(self):
        with patch.object(audit, "naver_api_top_market", side_effect=self._fake):
            rows, sources = audit.elite_universe()
        self.assertEqual(len(rows["KOSPI"]), 100)
        self.assertEqual(len(rows["KOSDAQ"]), 100)
        self.assertTrue(sources["KOSPI"].startswith("fake KR top-100"))

    def test_kospi_limit_widens_only_kospi(self):
        with patch.object(audit, "naver_api_top_market", side_effect=self._fake):
            rows, sources = audit.elite_universe(kospi_limit=250)
        self.assertEqual(len(rows["KOSPI"]), 250)
        self.assertEqual(len(rows["KOSDAQ"]), 100)
        self.assertTrue(sources["KOSPI"].startswith("fake KR top-250"))
        self.assertEqual(rows["KOSPI"][0][2], "KR")
        self.assertEqual(rows["KOSDAQ"][0][2], "KQ")


if __name__ == "__main__":
    unittest.main()
