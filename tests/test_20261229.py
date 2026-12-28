"""2026-12-29 の直し (休場・値段の停止・五十日の遅れ・関門・AI のモデルの順番) が戻らないかの試験。python -m tests.test_20261229 (取得も通知もしない)"""
import os
import tempfile
from datetime import datetime, timezone

import numpy as np
import pandas as pd

U = lambda *a: datetime(*a, tzinfo=timezone.utc)


def test_holiday_hours():
    from fxpred import market as m
    assert m.is_open(U(2026, 12, 25, 7)) and not m.is_open(U(2026, 12, 25, 8)) and m.holiday(U(2027, 1, 1, 12)) == "年始"
    assert not m.is_open(U(2026, 12, 31, 22)) and m.is_open(U(2028, 1, 3, 1)) and m.is_open(U(2026, 12, 30, 23))
    a, b = m.next_close(U(2026, 12, 31, 15))
    assert a == U(2026, 12, 31, 22) and b == U(2027, 1, 3, 20)          # 2027/1/1 は金曜 → 日曜の夜まで閉まる
    assert m.next_close(U(2026, 12, 30, 15)) is None and m.next_close(U(2027, 1, 1, 3)) is None


def test_no_false_alarm_after_holiday():
    """休場明けに『足の抜け』『止まっている』で合図を止めない。本当の抜け・停止は今までどおり見つける"""
    from fxpred import market
    from fxpred.org import health
    t = pd.date_range("2024-12-20", "2025-01-03 03:00", freq="1h", tz="UTC")          # 2025/1/1 は水曜 (週の中の休場)
    t = t[[market.is_open(x.to_pydatetime()) for x in t]]
    c = 150 + np.random.default_rng(0).normal(0, .05, len(t)).cumsum()
    h = pd.DataFrame({"Open": c, "High": c + .1, "Low": c - .1, "Close": c}, index=t)
    late = h[~((h.index >= "2025-01-01 22:00") & (h.index < "2025-01-02 00:00"))]      # Yahoo は開いて2時間後から出る
    assert health.check(late, pd.Timestamp("2025-01-03 03:30", tz="UTC"))["ok"], health.check(late, pd.Timestamp("2025-01-03 03:30", tz="UTC"))
    x = h[~((h.index >= "2025-01-02 10:00") & (h.index < "2025-01-02 16:00"))]
    assert not health.check(x, pd.Timestamp("2025-01-03 03:30", tz="UTC"))["ok"]
    assert not health.check(h[:-6], pd.Timestamp("2025-01-03 03:30", tz="UTC"))["ok"]


def test_stale_notice():
    from fxpred import quick
    f = lambda *a: U(*a).timestamp()
    p = dict(side=1, entry=160.0, stop=159.9)
    m = quick.stale_text(f(2026, 12, 29, 5), f(2026, 12, 29, 5, 40), [p])
    assert m and "損切り 159.90" in m[1] and quick.stale_text(f(2026, 12, 29, 5), f(2026, 12, 29, 5, 20), [p]) is None
    assert quick.stale_text(f(2026, 12, 25, 7, 59), f(2026, 12, 25, 12), [p]) is None          # 休場
    assert quick.stale_text(f(2026, 12, 25, 21), f(2026, 12, 27, 23), [p]) is None             # 週明けすぐ


def test_closing_note():
    from fxpred import positions as p
    d = tempfile.mkdtemp(); p.PATH, p.CLOSED, p.UREG = (os.path.join(d, x) for x in ("p.json", "c.csv", "l.csv")); p._user_closed = lambda: set()
    f = lambda *a: int(U(*a).timestamp())
    open(p.PATH, "w").write("[]")
    n = p.weekend_note(f(2026, 12, 31, 14, 5))
    assert "休場のお知らせ" in n[0] and "01/01 07時" in n[1] and "01/04 07時" in n[1], n
    assert p.weekend_note(f(2026, 12, 18, 14, 5)) is None and p.weekend_note(f(2026, 12, 30, 14, 5)) is None
    import json
    json.dump([dict(id="TL-1", side=1, entry=160.1, stop=160.0, target=210.0, key="TL", opened=1, expire=9e9, mode="trail", atr=.1, best=160.1, risk=.1, risk0=.1)], open(p.PATH, "w"))
    p.load = lambda: json.load(open(p.PATH))
    assert "休場前の確認" in p.weekend_note(f(2026, 12, 31, 14, 5))[0] and "週末前の確認" in p.weekend_note(f(2026, 12, 18, 14, 5))[0]


def test_gate_ignores_late_hourly_bars():
    """合図の足が新しければ毎時の足の遅れでは止めない。本当の警戒では止める"""
    from fxpred import signal_audit as sa
    from fxpred.org import money
    real, ds, ib, iv = pd.read_csv, money.day_stop, sa.inspector_block, sa._iv_stage
    now = f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M}"
    row = dict(time_utc=now, boss="停止", direction=0, overrides="リスク統括が警戒", risk_names="データの遅れ|介入警戒", risk_heavy="データの遅れ")
    pd.read_csv = lambda p, *a, **k: pd.DataFrame([row]) if str(p).endswith("boss.csv") else real(p, *a, **k)
    money.day_stop = lambda *a, **k: None; sa.inspector_block = lambda *a, **k: []; sa._iv_stage = lambda: 3
    try:
        g = lambda key, side=-1, **k: sa.gate(side, key=key, entry=160.0, stop=160.0 - side * .15, price=160.0, **k)[0]
        assert not g("GT", fresh=True) and g("GT") and not g("TL", 1, fresh=True)
        row["risk_heavy"] = "データの遅れ|指標警戒"; assert g("GT", fresh=True) and g("TL", 1, fresh=True)
        row["risk_heavy"] = "介入警戒"; assert g("GT", fresh=True) and not g("GTB", 1, fresh=True) and not g("TL", 1)
        row["risk_heavy"] = "データ監視"; assert g("GT", fresh=True)
        row.pop("risk_heavy"); assert g("GT", fresh=True)               # 前の形の記録は、今までどおり止める側
    finally:
        pd.read_csv, money.day_stop, sa.inspector_block, sa._iv_stage = real, ds, ib, iv


def test_gotobi_does_not_wait_five_minutes():
    from fxpred import gotobi_live as g, positions, scan, signal_audit
    got = []
    positions.load = lambda: []; positions.add = lambda *a, **k: got.append(a); scan.log_signal = lambda *a, **k: None
    g._notify_on = lambda k: True; signal_audit.gate = lambda *a, **k: (False, [])
    te = int(pd.Timestamp("2026-12-30 09:55", tz="Asia/Tokyo").timestamp())
    bars = [(te - 60 * k, 160.0, 160.02, 159.98, 160.01) for k in range(300, 0, -1)]
    out = g._leg({}, te + 40, bars, True, "GT", -1, (9, 55), (10, 40), "gt_day")
    assert out and "160.01" in out[0] + out[1], out                                       # 直前の足の終わりの値ですぐ送る
    late = bars + [(te + 60 * k, 160.0, 160.02, 159.98, 160.01) for k in range(7)]
    assert g._leg({}, te + 6 * 60, late, True, "GT", -1, (9, 55), (10, 40), "gt_day") is None      # 4分を過ぎたら送らない
    assert g._leg({}, te + 40, bars[:-4], True, "GT", -1, (9, 55), (10, 40), "gt_day") is None      # 古い足では入らない
    n = g._pre_notice({}, te - 600, True, 160.0)
    assert n and "3分を過ぎたら見送って" in n[0][1]


def test_live_tl_waits_for_new_bar():
    """最後の15分足が古い時は、前の合図を送り直さず、次の回にもう一度確かめる"""
    from fxpred import heartbeat, live_tl as L
    heartbeat.beat = lambda *a, **k: None
    now = pd.Timestamp.now(tz="UTC").floor("15min")
    t = pd.date_range(end=now - pd.Timedelta(minutes=30), periods=2600, freq="15min")
    x = pd.DataFrame({k: 160.0 for k in ("Open", "High", "Low", "Close")}, index=t)
    L._bars15 = lambda: x
    st = {}
    assert L.check(st, int(now.timestamp()) + 40, 160.0) == [] and "tl_slot" not in st


def test_busy_models_go_last():
    from fxpred.org import gem
    f = os.path.join(tempfile.mkdtemp(), "u.csv"); n = f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M:%S}"
    pd.DataFrame([dict(time_utc=n, model=m, outcome=o) for m, o, k in (("a", "fail", 9), ("b", "ok", 5), ("c", "fail", 2)) for _ in range(k)]).to_csv(f, index=False)
    gem.LEDGER = f
    assert gem.busy_last(["models/a", "models/b", "models/c"]) == ["models/b", "models/c", "models/a"]


if __name__ == "__main__":
    import subprocess, sys
    if len(sys.argv) > 1:
        globals()[sys.argv[1]](); sys.exit()
    bad = 0
    for k in [k for k in globals() if k.startswith("test_")]:          # 部品を差し替える試験があるので、1つずつ別のプロセスで動かす
        r = subprocess.run([sys.executable, "-m", "tests.test_20261229", k], capture_output=True, text=True)
        print("OK " if not r.returncode else "NG ", k, "" if not r.returncode else (r.stderr.strip().splitlines() or [""])[-1][:300]); bad += r.returncode != 0
    sys.exit(bool(bad))
