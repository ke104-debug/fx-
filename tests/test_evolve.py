"""python -m tests.test_evolve (取得も通知もしない。記録は一時フォルダ)"""
import os
import tempfile

import numpy as np
import pandas as pd

from fxpred import evolve as ev, positions as p


def _tmp():
    d = tempfile.mkdtemp()
    ev.POP, ev.LOG, ev.HIST, ev.BARS = (os.path.join(d, x) for x in ("e.json", "t.csv", "h.csv", "b.csv"))


def _raw(n=9000, seed=3):
    r = np.random.default_rng(seed)
    c = 150 + np.cumsum(r.normal(0, .04, n))
    i = pd.date_range("2025-01-06", periods=n, freq="15min", tz="UTC")
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"Open": o, "High": np.maximum(o, c) + .02, "Low": np.minimum(o, c) - .02, "Close": c}, index=i)


def _born(raw, k=6000, left=""):
    ev.save({"gen": 1, "team": [{"id": "T0001", "gene": {**ev.BENCH["A部"], "sl": 1.5}, "born": f"{raw.index[k]:%Y-%m-%d %H:%M}", "left": left}]})


def test_paper_only_after_birth_and_no_duplicates():
    _tmp(); raw = _raw(); _born(raw)
    assert ev.paper(raw) > 0
    a = pd.read_csv(ev.LOG)
    assert (pd.to_datetime(a.time_utc, utc=True) + pd.Timedelta(minutes=15) > raw.index[6000]).all()
    assert ev.paper(raw) == 0


def test_paper_same_when_added_step_by_step():
    """1日ずつ付けても、まとめて付けても同じ (未来の足を見ていない)"""
    _tmp(); raw = _raw(); _born(raw); ev.paper(raw)
    a = pd.read_csv(ev.LOG).sort_values(["id", "time_utc"]).reset_index(drop=True)
    _tmp(); _born(raw)
    for k in list(range(6100, len(raw), 96)) + [len(raw)]:
        ev.paper(raw.iloc[:k])
    b = pd.read_csv(ev.LOG).sort_values(["id", "time_utc"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_no_entry_after_leaving():
    _tmp(); raw = _raw(); _born(raw, left=f"{raw.index[7000]:%Y-%m-%d %H:%M}"); ev.paper(raw)
    a = pd.read_csv(ev.LOG); a = a[a.id == "T0001"]
    assert len(a) and (pd.to_datetime(a.time_utc, utc=True) < raw.index[7000]).all()


def test_choice_ignores_future():
    """選ぶ時刻より後の足を変えても、選ばれるチームは変わらない"""
    raw = _raw(12000); g = dict(list(ev.pool(30).items())); end = raw.index[9000]
    a = ev.choose(ev.prepare(raw[raw.index < end]), g, end, 5)
    x = raw.copy(); x.loc[x.index >= end] += 5
    assert a == ev.choose(ev.prepare(x[x.index < end]), g, end, 5) and len(a) == 5


def test_generation_swaps_and_keeps_bars():
    _tmp(); raw = _raw(12000); g = ev.pool(30)
    assert ev.generation(raw[:8000], raw.index[8000], g, 5) == 5
    ev.generation(raw, raw.index[-1], g, 5)
    now = [p for p in ev.load()["team"] if not p["left"]]
    assert len(now) == 5 and len({p["id"] for p in now}) == 5
    ev.keep_bars(raw[:100], raw.index[0]); k = ev.keep_bars(raw[50:200], raw.index[0])
    assert len(k) == 199 == len(pd.read_csv(ev.BARS)) and k.index.is_monotonic_increasing


def test_flow_watch_uses_long_bars():
    """長い足が『下でそろう』でなければ、短い1分足が下がっていても流れの通知をしない。足りない時も言わない"""
    n = 5 * 1440; t0 = 1798000000
    px = np.linspace(160.6, 160.1, n)
    bars = [(t0 - (n - i) * 60, x, x + .01, x - .01, x) for i, x in enumerate(px)]
    long_ = lambda s: pd.DataFrame({"Close": 150 + s * np.arange(5000) * .002})
    for d, want in ((long_(1), False), (long_(-1), True), (long_(-1).iloc[:300], False), (None, False)):
        p._FLOW_CACHE["d"] = d
        q = dict(id="U-1", side=1, entry=160., stop=159., key="U", opened=t0 - 3600)
        p._flow_watch(q, bars, [])
        assert ("trend" in q["flow_sent"]) is want
    p._FLOW_CACHE.clear()


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("OK", k)
