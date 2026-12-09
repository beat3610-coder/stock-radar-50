"""테마·급등 레이더 규칙 회귀 테스트(네트워크 없이 도는 순수 로직만).

  python test_theme_radar.py
"""
import unittest
from datetime import datetime

import pandas as pd

import premarket_news as pn
import theme_radar as tr


def _universe(**overrides):
    base = {
        "hist_through": "2026-12-08",
        "items": {
            "111110": {"name": "가나전자", "market": "KOSPI", "prev_close": 10000,
                       "vol_avg20": 100000, "high20": 10500, "shares": 10_000_000,
                       "max_ret5": 0.01},
            "222220": {"name": "다라바이오", "market": "KOSDAQ", "prev_close": 5000,
                       "vol_avg20": 100000, "high20": 5200, "shares": 20_000_000,
                       "max_ret5": 0.09},
            "333330": {"name": "마바소재", "market": "KOSDAQ", "prev_close": 20000,
                       "vol_avg20": 50000, "high20": 21000, "shares": 3_000_000,
                       "max_ret5": 0.02},
        },
    }
    base.update(overrides)
    return base


def _snapshot(rows):
    return pd.DataFrame(rows)


class ThemeRadarScanTest(unittest.TestCase):
    def test_direct_change_and_bands(self):
        snapshot = _snapshot([
            # +8%, 거래량 급증, 20일 신고가, 양봉 → A + C 해당
            {"Code": "111110", "Close": 10800, "Open": 10100, "High": 10900, "Low": 10000,
             "Volume": 1_200_000, "Amount": 10800 * 1_200_000},
            # +12%, 첫 급등 아님(직전 5일 +9%), 20일 신고가 → A만, C 미해당
            {"Code": "222220", "Close": 5600, "Open": 5100, "High": 5650, "Low": 5050,
             "Volume": 2_000_000, "Amount": 5600 * 2_000_000},
            # +0.5% → 어느 밴드도 아님
            {"Code": "333330", "Close": 20100, "Open": 20050, "High": 20150, "Low": 20000,
             "Volume": 500_000, "Amount": 20100 * 500_000},
        ])
        payload = tr.scan(_universe(), snapshot, now=datetime(2026, 12, 9, 9, 25, tzinfo=tr.KST))
        a_codes = {row["code"]: row for row in payload["A"]}
        b_codes = {row["code"]: row for row in payload["B"]}
        self.assertIn("111110", a_codes)
        self.assertTrue(a_codes["111110"]["c_band"])
        self.assertIn("222220", a_codes)
        self.assertFalse(a_codes["222220"]["c_band"])
        self.assertNotIn("333330", a_codes)
        # +12%는 B 밴드(7~22%) + 첫 급등 아님 → B 제외
        self.assertNotIn("222220", b_codes)
        # 등락률은 현재가 ÷ 직전 종가로 직접 계산한다(+8.0%)
        self.assertAlmostEqual(a_codes["111110"]["change_pct"], 8.0, places=2)
        self.assertEqual(a_codes["111110"]["stop_price"], 10260)

    def test_volume_multiple_is_day_projected_before_close(self):
        snapshot = _snapshot([
            {"Code": "111110", "Close": 10600, "Open": 10100, "High": 10650, "Low": 10050,
             "Volume": 1_200_000, "Amount": 10600 * 1_200_000},
        ])
        early = tr.scan(_universe(), snapshot, now=datetime(2026, 12, 9, 9, 25, tzinfo=tr.KST))
        # 원시 배수는 12배(1,200,000/100,000). 09:25(25분 경과)엔 하루 환산 390/25배가 곱해진다.
        self.assertAlmostEqual(early["A"][0]["vol_mult_raw"], 12.0, places=1)
        self.assertGreater(early["A"][0]["vol_mult"], early["A"][0]["vol_mult_raw"] * 10)
        late = tr.scan(_universe(), snapshot, now=datetime(2026, 12, 9, 15, 30, tzinfo=tr.KST))
        self.assertAlmostEqual(late["A"][0]["vol_mult"], 12.0, places=1)

    def test_high_break_required(self):
        snapshot = _snapshot([
            {"Code": "333330", "Close": 21500, "Open": 20200, "High": 21550, "Low": 20100,
             "Volume": 500_000, "Amount": 21500 * 500_000},
        ])
        universe = _universe()
        universe["items"]["333330"]["high20"] = 22000
        payload = tr.scan(universe, snapshot, now=datetime(2026, 12, 9, 10, 0, tzinfo=tr.KST))
        self.assertEqual(payload["A"], [])

    def test_universe_excludes_preferred_and_spac(self):
        listing = pd.DataFrame([
            {"Code": "005930", "Name": "삼성전자", "Market": "KOSPI", "Dept": "우량기업부",
             "Marcap": 1_000e8, "Stocks": 1_000, "Close": 70000},
            {"Code": "005935", "Name": "삼성전자우", "Market": "KOSPI", "Dept": "",
             "Marcap": 900e8, "Stocks": 100, "Close": 60000},
            {"Code": "111111", "Name": "가나스팩", "Market": "KOSDAQ", "Dept": "SPAC(소속부없음)",
             "Marcap": 900e8, "Stocks": 100, "Close": 2000},
            {"Code": "222222", "Name": "관리종목상사", "Market": "KOSDAQ", "Dept": "관리종목(소속부없음)",
             "Marcap": 900e8, "Stocks": 100, "Close": 2000},
            {"Code": "333333", "Name": "소형주", "Market": "KOSDAQ", "Dept": "벤처기업부",
             "Marcap": 100e8, "Stocks": 100, "Close": 2000},
        ])
        picked = set(tr.select_universe(listing)["Code"])
        self.assertEqual(picked, {"005930"})


class PremarketRulesTest(unittest.TestCase):
    def test_parse_datetime_formats(self):
        self.assertEqual(pn._parse_dt("202612090745").strftime("%Y-%m-%d %H:%M"), "2026-12-09 07:45")
        self.assertEqual(pn._parse_dt("20261209074512").hour, 7)
        self.assertEqual(pn._parse_dt("2026-12-08T17:27:34").hour, 17)
        self.assertIsNone(pn._parse_dt(""))

    def test_bad_news_is_not_good_news(self):
        self.assertTrue(any(word in "티슈진 임상 잇단 실패에 경영권 흔들" for word in pn.BAD_KEYWORDS))
        self.assertEqual(pn._classify("(주)코오롱 단일판매ㆍ공급계약체결", pn.DISCLOSURE_KEYWORDS),
                         "단일판매·공급계약")
        self.assertEqual(pn._classify("주주명부폐쇄기간 또는 기준일 설정", pn.DISCLOSURE_KEYWORDS), None)


if __name__ == "__main__":
    unittest.main(verbosity=2)
