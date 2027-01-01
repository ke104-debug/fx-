"""python -m tests.test_rules_20270101  封印・打ち切り・通貨の枠・五十日の足待ち"""
import os
import tempfile

import numpy as np
import pandas as pd

from fxpred import cutoff, exposure as x, gotobi_live as g, lab_tests as lt


def test_seal_once():
    lt.RESERVE = os.path.join(tempfile.mkdtemp(), "r.csv"); r = np.random.default_rng(0)
    a = lt.open_once("k", "t", r.normal(1, 1, 100)); b = lt.open_once("k", "t", r.normal(-1, 1, 100))
    assert a["verdict"] == "封印でも通過" and b["verdict"] == a["verdict"] and len(pd.read_csv(lt.RESERVE)) == 1
    assert lt.need_t()[1] > a["need_t"] and lt.open_once("z", "t", r.normal(-1, 1, 100))["verdict"] == "封印で落ちた"


def test_cutoff():
    R = lambda m, n: pd.Series(np.full(n, m))
    assert cutoff.judge(R(-.2, 50), 99, 1) and not cutoff.judge(R(-.2, 49), 99, 1) and not cutoff.judge(R(.1, 300), 99, 60)
    assert cutoff.judge(R(-1., 20), 19, 1) and cutoff.judge(R(.01, 200), 99, 1) and cutoff.judge(R(1., 5), 99, 52)
    p = os.path.join(tempfile.mkdtemp(), "p.csv")
    pd.DataFrame({"date": ["2026-11-01", "2026-11-01", "2026-12-30"], "by": ["AI", "利用者の案", "AI"], "status": ["提案"] * 3}).to_csv(p, index=False)
    assert cutoff.expire(p, "date", True, pd.Timestamp("2027-01-01", tz="UTC")) == (1, 1)
    assert pd.read_csv(p).status.tolist() == ["期限切れ", "提案", "提案"]


def test_exposure():
    assert x.room("EURJPY", 1, [("USDJPY", 1, 1.)]) == 0 and x.room("EURJPY", -1, [("USDJPY", 1, 1.)]) == 1
    assert x.room("EURJPY", 1, [("USDJPY", 1, .4)]) == .6 and x.room("USDJPY", 1, []) == 1


def test_gotobi_wait():
    te = 1_800_000_000; old = [(te - 600, 1, 1, 1, 1.)]; calls = []
    def fetch():
        calls.append(1); return old if len(calls) < 2 else old + [(te, 2., 2., 2., 2.)]
    assert g._bar_at(old, te) == [] and g._wait_bar(old, te, te + 46, fetch, lambda s: None) == ([(te, 2., 2., 2., 2.)], 40)
    assert g._wait_bar(old + [(te - 240, 1, 1, 1, 3.)], te, te, lambda: None, lambda s: None) == ([(te, 3.)], 80)


if __name__ == "__main__":
    for f in (test_seal_once, test_cutoff, test_exposure, test_gotobi_wait):
        f()
    print("OK")
