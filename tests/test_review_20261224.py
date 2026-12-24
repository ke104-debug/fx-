"""2026-12-24 の見直しで直した不備が戻らないかの試験。python -m tests.test_review_20261224 で全部動く (取得も通知もしない)"""
import json
import os
import tempfile

import numpy as np
import pandas as pd


def _tmp_positions(ps):
    from fxpred import positions as p
    d = tempfile.mkdtemp()
    p.PATH, p.CLOSED, p.UREG = (os.path.join(d, x) for x in ("positions.json", "closed.csv", "log.csv"))
    json.dump(ps, open(p.PATH, "w"))
    return p


def _pos(**k):
    t0 = 1798000000
    return {**dict(id=f"TL-{t0}", side=1, entry=160.10, stop=160.0, target=210.0, key="TL", opened=t0, expire=t0 + 86400 * 5,
                   mode="trail", atr=.1, best=160.1, risk=.1, risk0=.1), **k}


def test_6_gap_stop_uses_open():
    """値段が飛んで損切りを越えた時は、足の始まりの値で記録する"""
    t0 = 1798000000
    p = _tmp_positions([_pos()])
    p.check([(t0 + 60, 160.1, 160.12, 160.08, 160.1), (t0 + 3 * 86400, 159.2, 159.3, 159.1, 159.25)])
    assert abs(pd.read_csv(p.CLOSED).pips.iat[0] + 90) < 0.2
    p = _tmp_positions([_pos()])       # 足の中で届いただけなら、今までどおり損切りの値
    p.check([(t0 + 60, 160.1, 160.12, 160.08, 160.1), (t0 + 120, 160.05, 160.06, 159.95, 159.97)])
    assert abs(pd.read_csv(p.CLOSED).pips.iat[0] + 10) < 0.2
    p = _tmp_positions([_pos(side=-1, entry=160.1, stop=160.2, best=160.1)])      # 売り
    p.check([(t0 + 60, 160.1, 160.12, 160.08, 160.1), (t0 + 120, 160.5, 160.6, 160.4, 160.5)])
    assert abs(pd.read_csv(p.CLOSED).pips.iat[0] + 40) < 0.2


if __name__ == "__main__":
    import sys
    bad = 0
    for k, f in list(globals().items()):
        if k.startswith("test_") and callable(f):
            try:
                f(); print("OK ", k)
            except Exception as e:
                bad += 1; print("NG ", k, type(e).__name__, e)
    sys.exit(bool(bad))
