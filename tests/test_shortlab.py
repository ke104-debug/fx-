"""python -m tests.test_shortlab"""
import os
import tempfile

import numpy as np
import pandas as pd

from fxpred import shortlab as s


def _raw(seed=1):
    i = pd.date_range("2026-01-05", "2026-12-18", freq="15min", tz="UTC"); i = i[i.dayofweek < 5]
    c = 150 + np.cumsum(np.random.default_rng(seed).normal(0, .03, len(i)))
    return pd.DataFrame({"Open": c, "High": c, "Low": c, "Close": c}, index=i)


def test_no_future():
    """その時刻より後の値段を変えても、入る向きは変わらない"""
    raw = _raw(); r = np.random.default_rng(2); cut = pd.Timestamp("2026-09-10 12:00", tz="Asia/Tokyo")
    x = raw.copy(); x.loc[x.index > cut] += 3
    A, B = s.Table(raw), s.Table(x); n = 0
    for _ in range(400):
        g = s.rand(r)
        k = np.asarray([d + pd.Timedelta(minutes=g["a"]) <= cut.tz_localize(None) for d in A.D])
        np.testing.assert_array_equal(A.pips(g)[0][k], B.pips(g)[0][k]); n += np.isfinite(A.pips(g)[0][k]).sum()
    assert n > 1000


def test_paper_after_birth_once():
    from fxpred import lab_tests as lt
    lt.SEAL0 = pd.Timestamp("2030-01-01", tz="UTC")      # この試験の足は全部 2026年なので、封印を外して動かす
    d = tempfile.mkdtemp(); s.STATE, s.LOG, s.PAPER = (os.path.join(d, x) for x in "abc")
    raw = _raw(); s.research(raw, 300, "2026-11-01")
    assert s.paper(raw) > 0 and s.paper(raw) == 0
    assert (pd.read_csv(s.PAPER).day >= "2026-11-01").all()
    assert "今回 300通り" in s.report()[0]


def test_judge_rejects_luck():
    D = pd.bdate_range("2004-01-01", "2026-12-01"); got = np.zeros(len(D), bool); r = np.random.default_rng(0)
    x = r.normal(-.5, 3, len(D)); x[::25] += 60                       # 平均はプラスだが、大当たりだけ
    ok, why, _ = s.judge(x, D, got, 4.); assert not ok and "大当たり頼み" in why
    assert s.judge(r.normal(1.5, 6, len(D)) , D, got, 4.)[0]


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("OK", k)
