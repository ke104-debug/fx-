"""python -m tests.test_research_report"""
import os
import tempfile

import pandas as pd

from fxpred import research_report as r


def test_diff_and_bad_price():
    d = tempfile.mkdtemp()
    for k in ("MEMORY", "SCALP", "ORG2", "SHORT", "EUR", "EVO", "EVO_BARS"):
        setattr(r, k, os.path.join(d, k))
    pd.DataFrame({"time_utc": ["2026-12-25 00:00:00+00:00"], "Close": [162.0]}).to_csv(r.EVO_BARS, index=False)
    s = pd.DataFrame({"time_utc": ["2026-12-25 00:05", "2026-12-25 00:10"], "R": [1.0, 9.0], "price": [162.1, 159.9]})
    s.to_csv(r.SCALP, index=False)
    m = pd.DataFrame([["2026-12-25", "a", f"研究{i}", "不採用", "x"] for i in range(5)], columns=["date", "source", "item", "verdict", "why"])
    m.to_csv(r.MEMORY, index=False)
    L, st = r.build({}); t = "\n".join(L)
    assert "通算 1回・平均 +1.00R" in t and "おかしい 1回" in t and "研究4" in t and "研究1" not in t
    L, st2 = r.build(st); t = "\n".join(L)
    assert "結論の出た研究はなし" in t and "前回から なし" in t and st2["seen"] == st["seen"]


if __name__ == "__main__":
    test_diff_and_bad_price(); print("OK")
