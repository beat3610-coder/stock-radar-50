import unittest
from unittest.mock import Mock

from naver_api_universe import naver_api_top100, naver_api_top_market


def paged_session(market="KOSPI", total=400, page_size=100, per_page=None):
    """A session whose ranking endpoint returns successive market-cap pages."""
    pages = []
    size = per_page or page_size
    for start in range(0, total, size):
        items = [{"itemcode": f"{i:06d}", "itemname": f"회사{i}", "marketType": market}
                 for i in range(start + 1, min(start + size, total) + 1)]
        pages.append(items)
    responses = []
    for items in pages:
        response = Mock()
        response.json.return_value = {"items": items}
        response.raise_for_status.return_value = None
        responses.append(response)
    session = Mock()
    session.headers = {}
    session.get.side_effect = responses
    return session


class NaverApiTopMarketTests(unittest.TestCase):
    def test_top100_keeps_legacy_behaviour(self):
        rows, source = naver_api_top100("KR", session=paged_session())
        self.assertEqual(len(rows), 100)
        self.assertIn("KOSPI", source)
        self.assertIn("top-100", source)

    def test_kospi_250_pages_past_the_first_block(self):
        rows, source = naver_api_top_market("KR", 250, session=paged_session())
        self.assertEqual(len(rows), 250)
        self.assertEqual(rows[-1][0], "000250")
        self.assertIn("top-250", source)

    def test_duplicate_items_do_not_count_towards_the_limit(self):
        session = Mock()
        response = Mock()
        response.json.return_value = {"items": [{"itemcode": "005930", "itemname": "삼성전자",
                                                 "marketType": "KOSPI"}]}
        response.raise_for_status.return_value = None
        session.headers = {}
        session.get.return_value = response
        with self.assertRaises(RuntimeError):
            naver_api_top_market("KR", 250, session=session)

    def test_short_ranking_fails_closed(self):
        with self.assertRaises(RuntimeError):
            naver_api_top_market("KR", 250, session=paged_session(total=120))

    def test_invalid_limit_rejected(self):
        with self.assertRaises(ValueError):
            naver_api_top_market("KR", 0)

    def test_etf_and_preferred_are_filtered_before_counting(self):
        items = [{"itemcode": f"{i:06d}", "itemname": f"ETF{i}", "marketType": "KOSPI"}
                 for i in range(1, 50)]
        items += [{"itemcode": f"{i:06d}", "itemname": f"회사{i}", "marketType": "KOSPI"}
                  for i in range(100, 160)]
        response = Mock()
        response.json.return_value = {"items": items}
        response.raise_for_status.return_value = None
        session = Mock()
        session.headers = {}
        session.get.return_value = response
        with self.assertRaises(RuntimeError):
            naver_api_top_market("KR", 100, session=session)


if __name__ == "__main__":
    unittest.main()
