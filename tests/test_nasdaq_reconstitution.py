"""Nasdaq-100 is 100 companies; official December changes must be reflected."""
import sys
import types

import pandas as pd
import universe as u

def test_december_reconstitution_keeps_100_companies():
    assert u.NASDAQ_SNAPSHOT_ASOF=="2026-12-21"
    assert len(u.NASDAQ_SNAPSHOT)==len(set(u.NASDAQ_SNAPSHOT))==100
    assert {"ANT","GM","HLT","KMB","MDLN"}<=set(u.NASDAQ_SNAPSHOT)
    assert not {"ALNY","CRWV","DXCM","MCHP","ODFL"} & set(u.NASDAQ_SNAPSHOT)
    assert "GOOGL" in u.NASDAQ_SNAPSHOT and "GOOG" not in u.NASDAQ_SNAPSHOT
    assert "SPCX" in u.NASDAQ_SNAPSHOT and {"HON","HONA"}<=set(u.NASDAQ_SNAPSHOT)

def test_older_public_list_cannot_override_effective_changes(monkeypatch):
    class FakeDate(__import__("datetime").date):
        @classmethod
        def today(cls):return cls(2026,12,24)
    monkeypatch.setattr(u.dt,"date",FakeDate)
    old=dict(zip(["ANT","GM","HLT","KMB","MDLN"],["ALNY","CRWV","DXCM","MCHP","ODFL"]))
    stale=pd.DataFrame({"Ticker":[old.get(t,t) for t in u.NASDAQ_SNAPSHOT]+["GOOG"],
                        "Company":["X"]*101})
    monkeypatch.setitem(sys.modules,"requests",types.SimpleNamespace(
        get=lambda *a,**k:types.SimpleNamespace(raise_for_status=lambda:None,text="fake HTML")))
    monkeypatch.setattr(u.pd,"read_html",lambda *_:[stale])
    rows,source=u.nasdaq_top100()
    assert [r[0] for r in rows]==u.NASDAQ_SNAPSHOT
    assert "2026-12-21" in source and "공식 정기변경" in source

def test_current_public_list_keeps_existing_one_share_class_policy(monkeypatch):
    current=pd.DataFrame({"Ticker":u.NASDAQ_SNAPSHOT+["GOOG"],"Company":["X"]*101})
    monkeypatch.setitem(sys.modules,"requests",types.SimpleNamespace(
        get=lambda *a,**k:types.SimpleNamespace(raise_for_status=lambda:None,text="fake HTML")))
    monkeypatch.setattr(u.pd,"read_html",lambda *_:[current])
    rows,source=u.nasdaq_top100()
    assert len(rows)==100 and [r[0] for r in rows]==u.NASDAQ_SNAPSHOT
    assert "Wikipedia" in source
