"""python -m tests.test_eurpaper"""
import os
import tempfile

import numpy as np
import pandas as pd

from fxpred import eurpaper as e


def _raw(n=14000, seed=3):
    i = pd.date_range("2026-11-02", periods=n * 2, freq="15min", tz="UTC"); i = i[i.dayofweek < 5][:n]
    r = np.random.default_rng(seed); c = 180 + np.cumsum(r.normal(0, .05, len(i))); o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"Open": o, "High": np.maximum(o, c) + r.uniform(0, .08, len(i)), "Low": np.minimum(o, c) - r.uniform(0, .08, len(i)), "Close": c}, index=i)


def test_no_future():
    """後の足が増えても、もう終わった取引は変わらない"""
    raw = _raw()
    for p in e.PLANS.values():
        a, b = e.trades(raw.iloc[:12000], p), e.trades(raw, p)
        assert len(a) >= (1 if "tf" in p else 6)
        pd.testing.assert_frame_equal(a, b.iloc[:len(a)].reset_index(drop=True))


def test_once():
    e.LOG = os.path.join(tempfile.mkdtemp(), "x.csv"); raw = _raw()
    assert e.main(lambda s: raw) > 0 and e.main(lambda s: raw) == 0


if __name__ == "__main__":
    test_no_future(); test_once(); print("OK")
