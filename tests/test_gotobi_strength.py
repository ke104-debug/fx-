"""python -m tests.test_gotobi_strength"""
import pandas as pd
from fxpred import gotobi_live as g


def test_strength():
    for d, buy, sell in (("2027-01-08", True, False), ("2026-12-30", True, True), ("2027-01-15", False, False), ("2027-03-25", False, True), ("2027-04-30", True, False)):
        k = g.strength(pd.Timestamp(d)); assert (k["GTB"], k["GT"]) == (buy, sell), (d, k)


def test_eve_notice_once():
    g._notify_on = lambda k: True
    st, t = {}, lambda s: int(pd.Timestamp(s, tz="Asia/Tokyo").timestamp())
    assert g._eve_notice(st, t("2027-01-07 20:50")) == []
    m = g._eve_notice(st, t("2027-01-07 21:05")); assert len(m) == 1 and "01/08" in m[0][0] and "3連休" in m[0][1]
    assert g._eve_notice(st, t("2027-01-07 21:10")) == []
    assert g._eve_notice({}, t("2027-01-06 21:05")) == []


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("OK", k)
