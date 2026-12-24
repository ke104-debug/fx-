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


def test_5_old_row_does_not_stop_new_signals():
    """過去の合図の点検の NG では新しい合図を止めない。今送る合図そのものがおかしい時は止める"""
    from fxpred import signal_audit as sa
    from fxpred.org import money
    now = f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M}"
    real, stop0 = pd.read_csv, money.day_stop
    ng = pd.DataFrame([{"time_utc": now, "check": "損切り・利確の向き", "ok": False, "detail": "2026-12-17 12:45 入る値段 161.718 が…"},
                       {"time_utc": now, "check": "合図と作戦の条件", "ok": False, "detail": "2026-12-01 01:00 H4: …"}])
    boss = pd.DataFrame([{"time_utc": now, "boss": "承認", "direction": 0, "overrides": "", "risk_names": ""}])
    money.day_stop = lambda *a, **k: None
    pd.read_csv = lambda p, *a, **k: ng if str(p).endswith("inspector.csv") else boss if str(p).endswith("boss.csv") else real(p, *a, **k)
    try:
        assert sa.gate(1, "TL", entry=160.0, stop=159.9, price=160.0)[0] is False      # 直す前は True (12/17〜12/23 の停止)
        assert sa.gate(1, "TL", entry=160.0, stop=160.1, price=160.0)[0] is True       # 損切りが逆側
        assert sa.gate(-1, "SF", entry=160.0, stop=160.1, target=160.5)[0] is True     # 利確が逆側
        assert sa.gate(1, "MC", entry=float("nan"), stop=159.9)[0] is True
        assert sa.gate(1, "MC", entry=163.0, stop=159.9, price=160.0)[0] is True       # 値段がおかしい
        ng.loc[0, ["check", "detail"]] = ["見張り中の取引", "TL-1 損切りが逆側"]
        assert sa.gate(1, "TL", entry=160.0, stop=159.9)[0] is True and sa.gate(1, "MC", entry=160.0, stop=159.9)[0] is False
    finally:
        pd.read_csv, money.day_stop = real, stop0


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
