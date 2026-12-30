"""python -m tests.test_gain_watch"""
import pandas as pd

from fxpred import gotobi_live as g, positions as p


def _run(prices, side):
    got = []
    p._emit = lambda q, out, m: got.append(m[0])
    q = dict(id="U-1", side=side, entry=162.0, opened=0, key="U")
    bars = []
    for i, x in enumerate(prices):
        bars.append((i * 60, x, x, x, x))
        p._gain_watch(q, bars, [])
    return got


def test_gain_then_fade_once():
    for side in (1, -1):
        m = _run([162 + side * k / 100 for k in (0, 5, 15, 20, 18, 12, 9, 8, 20, 3)], side)
        assert len(m) == 2 and "含み益 +15" in m[0] and "半分以下" in m[1], m
    assert _run([162, 162.09, 161.9], 1) == []


def test_exit_notice():
    t = lambda s: int(pd.Timestamp(s, tz="Asia/Tokyo").timestamp())
    g._notify_on = lambda k: True
    p.load = lambda: [dict(key="U", side=1, entry=162.725, opened=t("2027-01-08 08:09"))]
    st = {}
    assert g._exit_notice(st, t("2027-01-08 09:35")) == []
    m = g._exit_notice(st, t("2027-01-08 09:46")); assert len(m) == 1 and "162.725" in m[0][1]
    assert g._exit_notice(st, t("2027-01-08 09:51")) == [] and g._exit_notice({}, t("2027-01-07 09:46")) == []


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("OK", k)
