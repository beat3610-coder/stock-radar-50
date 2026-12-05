"""업종 조회(네이버 증권 업종분류 + 커밋 스냅샷) 회귀 테스트. 네트워크 없음."""
import json

import pytest

import sectors
import universe


def test_enrich_rows_uses_snapshot_first_and_never_guesses():
    rows = [("005930", "삼성전자", "업종 확인 불가"), ("000660", "SK하이닉스", "")]
    snapshot = {"captured": "2026-12-05", "sectors": {"005930": "반도체와반도체장비"}}
    out, note = sectors.enrich_rows(rows, snapshot=snapshot, live=False)
    assert out[0] == ("005930", "삼성전자", "반도체와반도체장비")
    # 스냅샷에도 없고 실시간 조회를 끄면 '업종 확인 불가'로 남는다(추측 금지).
    assert out[1] == ("000660", "SK하이닉스", "업종 확인 불가")
    assert "업종 1/2 확인" in note


def test_enrich_rows_fetches_only_codes_missing_from_the_snapshot():
    asked = []

    def fetcher(code):
        asked.append(code)
        return {"000660": "반도체와반도체장비"}.get(code, "")

    rows = [("005930", "삼성전자", "업종 확인 불가"), ("000660", "SK하이닉스", "업종 확인 불가")]
    out, note = sectors.enrich_rows(rows, snapshot={"sectors": {"005930": "반도체와반도체장비"}},
                                    fetcher=fetcher)
    assert asked == ["000660"]
    assert [row[2] for row in out] == ["반도체와반도체장비", "반도체와반도체장비"]
    assert "실시간 1" in note


def test_enrich_rows_keeps_existing_sectors_untouched():
    def fetcher(code):  # 호출되면 안 된다.
        raise AssertionError("이미 업종이 있는 종목은 조회하지 않는다")

    rows = [("005930", "삼성전자", "KRX 업종분류 20261204 값")]
    out, _note = sectors.enrich_rows(rows, snapshot={"sectors": {}}, fetcher=fetcher)
    assert out == rows


def test_naver_industry_skips_failures_and_reports_them():
    def fetcher(code):
        if code == "005930":
            return "반도체와반도체장비"
        raise RuntimeError("naver down")

    found, problems = sectors.naver_industry(["005930", "000660"], fetcher=fetcher)
    assert found == {"005930": "반도체와반도체장비"}
    assert problems and problems[0]["ticker"] == "000660"


def test_build_snapshot_drops_unresolved_sectors():
    snapshot = sectors.build_snapshot({"KR": [("005930", "삼성전자", "반도체와반도체장비"),
                                              ("000660", "SK하이닉스", "업종 확인 불가")]},
                                      captured="2026-12-05")
    assert snapshot["captured"] == "2026-12-05"
    assert snapshot["markets"] == {"KR": 1}
    assert snapshot["sectors"] == {"005930": "반도체와반도체장비"}
    assert "000660" not in snapshot["names"]


def test_committed_snapshot_covers_the_korean_universe():
    """Render에서 KRX·KIND가 막혀도 업종이 뜨도록, 커밋 스냅샷이 200종목을 채워야 한다."""
    snapshot = sectors.load_snapshot()
    assert snapshot["captured"], "data/kr_sectors.json 기준일 없음"
    assert len(snapshot["sectors"]) >= 190, len(snapshot["sectors"])
    assert all(sectors._clean(value) and value != sectors.UNKNOWN
               for value in snapshot["sectors"].values())
    # 실제 네이버 업종명 형태(공백 없는 한글 업종명)인지 확인한다.
    assert "반도체와반도체장비" in snapshot["sectors"].values()


def test_get_universe_fills_sectors_when_the_naver_ranking_has_none(monkeypatch):
    import naver_api_universe

    rows = [(f"{i:06d}", f"종목{i}", "업종 확인 불가") for i in range(1, 101)]
    monkeypatch.setattr(naver_api_universe, "naver_api_top100",
                        lambda market: (rows, f"test {market} ranking"))
    # 스냅샷이 채우고, 테스트에서는 네트워크 조회를 하지 않는다.
    monkeypatch.setattr(sectors, "load_snapshot",
                        lambda path=sectors.SNAPSHOT_PATH: {"captured": "test",
                                                          "sectors": {f"{i:06d}": "테스트업종"
                                                                      for i in range(1, 101)}})
    monkeypatch.setattr(sectors, "naver_industry",
                        lambda *args, **kwargs: ({}, []))
    data = universe.get_universe(include_us=False)
    assert len(data["KR"]) == 102          # 필수 ETF 2종 포함
    assert sum(1 for row in data["KR"] if row[3] == sectors.UNKNOWN) == 0
    assert "업종 네이버 증권 100/100 확인" in data["KR_source"]
