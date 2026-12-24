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


def test_4_readiness_counts_four_weeks():
    """準備度の NG の数は、3日で消える点検の記録ではなく台帳から4週間分を数える。決まりを変える前の合図は数えない"""
    from fxpred.org import readiness as r
    now = pd.Timestamp.now(tz="UTC")
    d = lambda days: f"{now - pd.Timedelta(days=days):%Y-%m-%d %H:%M}"
    iss = pd.DataFrame([{"check": c, "first_utc": d(k), "last_utc": d(k), "status": s, "resolved_utc": d(k)} for c, k, s in (
        ("記録の消え方", 20, "解決 (3回続けて OK)"), ("利用者の取引の見張り", 10, "解決 (3回続けて OK)"), ("利用者の取引の見張り", 10, "重複 (まとめた)"),
        ("見張り中の取引", 40, "解決 (3回続けて OK)"))])
    empty = pd.DataFrame(columns=["time_utc", "check", "ok", "title"])
    real = pd.read_csv
    pd.read_csv = lambda p, *a, **k: iss.copy() if str(p).endswith("issues.csv") else empty.copy() if str(p).endswith(("inspector.csv", "notify_log.csv")) else real(p, *a, **k)
    try:
        g = {n: (ok, v) for n, ok, v in r.stability()}
    finally:
        pd.read_csv = real
    assert g["見張り・突き合わせの点検の NG 0回"] == (False, "1回") and g["記録が消えた・書き換わった 0回"] == (False, "1回")
    assert r.rule_since("TL") > r.FREEZE and r.rule_since("SF") == r.FREEZE


def test_7_summary_leaves_a_trace():
    """週末の研究所が送った通知・送れなかった通知の記録が保存される"""
    root = os.path.join(os.path.dirname(__file__), "..")
    y = open(os.path.join(root, ".github", "workflows", "weekend-lab.yml")).read()
    assert "journal/notify_log.csv" in [x for x in y.splitlines() if "save.sh" in x][0]
    from fxpred import notify
    got, post, log = [], notify._post, notify._log
    os.environ["DISCORD_WEBHOOK_URL"] = "https://example.invalid/x"
    try:
        notify._log = got.append
        notify._post = lambda req: None
        notify.send("A", "b")
        def ng(req):
            raise OSError("x")
        notify._post = ng
        try:
            notify.send("B", "b")
        except OSError:
            pass
    finally:
        notify._post, notify._log = post, log
        del os.environ["DISCORD_WEBHOOK_URL"]
    assert got == ["A", "(送れず) B"]


def test_1_brake_sees_real_size():
    """全停止の判定が、利用者の実際の量 (口座の見積もり) を見る。見積もれない時は1回2%と仮定して大きめに数える"""
    from fxpred import sizing
    from fxpred.org import riskauto as ra
    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, "journal"))
    n = 20            # 10pips の負けが20回。普段の3万通貨で1回 3,000円 = 見本の口座10万円の3%
    pd.DataFrame([{"id": f"U-{i}", "side": 1, "entry": 160.0, "exit": 159.9, "pips": -10.0, "result": "損切り", "opened": f"2027-01-{i + 1:02d} 01:00",
                   "closed": f"2027-01-{i + 1:02d} 02:00", "risk_pips": 10.0} for i in range(n)]).to_csv(os.path.join(d, "journal", "closed.csv"), index=False)
    keep = (sizing.ROOT, sizing._since, ra.LATCH, ra._state, ra.user_results)
    sizing.ROOT, sizing._since = d, lambda b: "2026-12-31 00:00"
    ra.LATCH = os.path.join(d, "latch.json")
    state = {"reset_utc": ""}
    ra._state = lambda: state
    env = {k: os.environ.pop(k, None) for k in ("ACCOUNT_BALANCE", "USUAL_UNITS")}
    sig = {"ok": True, "dd_pct": 0.0, "max_dd_pct": 0.0}
    try:
        os.environ.update(ACCOUNT_BALANCE="100000", USUAL_UNITS="30000")
        sizing._EST.clear()
        lv = ra.level(sig)
        assert lv["level"] == "stopped" and abs(lv["dd"]["user_dd_pct"] - 60) < 0.1, lv      # 直す前は 4.8% で normal
        assert "60" not in ra.stop_message(lv)                                                # 公開のログに % を出さない
        assert set(json.load(open(ra.LATCH))) == {"note", "level", "since_utc"}
        os.environ["ACCOUNT_BALANCE"] = "40000"; sizing._EST.clear()                          # 金額を書き換えても段階は下がらない
        sizing._since = lambda b: "2027-02-01 00:00"
        assert ra.level(sig)["level"] == "stopped"
        state["reset_utc"] = f"{pd.Timestamp.now(tz='UTC') + pd.Timedelta(minutes=2):%Y-%m-%d %H:%M}"      # 人が解除した
        assert ra.level(sig)["level"] == "normal"
        state["reset_utc"] = ""; os.remove(ra.LATCH)
        del os.environ["ACCOUNT_BALANCE"]; sizing._EST.clear()                                # 見積もれない時
        ra.user_results = lambda: pd.DataFrame({"t": pd.date_range("2027-01-01", periods=n, freq="D", tz="UTC"), "R": -1.0})
        lv = ra.level(sig)
        assert abs(lv["dd"]["user_dd_pct"] - 33.2) < 0.1 and lv["level"] == "stopped" and "仮定" in ra.describe(lv)
    finally:
        sizing.ROOT, sizing._since, ra.LATCH, ra._state, ra.user_results = keep
        sizing._EST.clear()
        for k, v in env.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v
    ev = pd.DataFrame({"t": pd.date_range("2027-01-01", periods=10, freq="h", tz="UTC"), "R": -1.0, "key": "TL"})
    assert abs(ra.drawdown(ev)["dd_pct"] - (1 - (1 - ra.base_pct("TL") / 100) ** 10) * 100) < 0.02      # 合図は作戦ごとの張りで


def _score_env(sig, positions_=(), closed=()):
    """採点の試験用の記録 (signals・positions・closed) を置き、periodic を返す"""
    from fxpred import dailyplan as dp, periodic as pe
    p = _tmp_positions(list(positions_))
    d = os.path.dirname(p.PATH)
    pd.DataFrame(sig).to_csv(os.path.join(d, "signals.csv"), index=False)
    if closed:
        pd.DataFrame(closed).to_csv(p.CLOSED, index=False)
    pe.SIGNALS, dp.J = os.path.join(d, "signals.csv"), d
    return pe


def test_2_scoring_same_as_live():
    """送らなかった合図の採点: 最初の1時間の損切りを見る・見張り中の取引を勝ちに数えない・追いかけの決済を本番と同じに数える"""
    from fxpred import positions
    ix = pd.date_range("2026-12-14 00:00", periods=400, freq="15min", tz="UTC")
    m = pd.DataFrame({"Open": 160.0, "High": 160.05, "Low": 159.95, "Close": 160.0}, index=ix)       # ATR 0.10
    t = pd.Timestamp("2026-12-15 02:00", tz="UTC")
    row = dict(time_utc=f"{t:%Y-%m-%d %H:%M}", strategy="x", side=1, entry=160.0, stop=159.9, target=np.nan, confidence=0, verdict="見送り(関門)", key="TL", sent=False)
    a = m.copy(); a.loc[t, "Low"] = 159.85                                    # 入って15分で損切り、その後は大きく上がる
    a.loc[t + pd.Timedelta(hours=2):, ["Open", "High", "Low", "Close"]] += 1.0
    h = a.resample("1h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
    r = _score_env([row]).evaluate_signals(h, fine=a).iloc[0]
    assert r.result == "損切り" and abs(r.pips + 10) < 0.2                     # 直す前は 利確 +20pips
    b = m.copy(); k = t + pd.Timedelta(hours=1)                                # 5R 伸びて、4ATR 下がって追いかけの決済
    b.loc[k, ["High", "Close"]] = [160.5, 160.45]
    b.loc[k + pd.Timedelta(minutes=15), ["Open", "High", "Low", "Close"]] = [160.45, 160.46, 160.0, 160.0]
    r = _score_env([row]).evaluate_signals(h, fine=b).iloc[0]
    assert r.result == "追いかけの決済" and abs(r.pips - 10) < 0.2, r           # 160.5 - 4 x 0.10
    op = positions.make(1, 160.0, 159.9, 210.0, "TL", int(t.timestamp()), atr=.1)
    for ps, want in ((), "追いかけの決済"), ([op], "判定待ち"):                 # 見張り中 (建玉がある) なら採点しない
        r = _score_env([{**row, "sent": True}], ps).evaluate_signals(h, fine=b).iloc[0]
        assert r.result == want, (r.result, want)
    from fxpred.org import money
    _score_env([{**row, "sent": True}], [op])
    ev = money.results(h)
    assert not len(ev), ev                                                     # 1日の損失の上限に、まだ終わっていない勝ちが入らない


def test_3_lab_release_and_random():
    """週末の研究所: 発表の前後5分は入らない・発表で飛んだ損切りは不利な値・適当に入る比較は同じ時刻と同じ流れの向き"""
    from fxpred import weekend_lab as wl, zoo
    rng = np.random.default_rng(0)
    t = pd.date_range("2024-01-01", "2024-07-01", freq="1min", tz="UTC"); t = t[t.dayofweek < 5]
    c = 150 + np.cumsum(rng.normal(0, 0.006, len(t))); o = np.r_[150, c[:-1]]
    m1 = pd.DataFrame({"Open": o, "High": np.maximum(o, c) + .002, "Low": np.minimum(o, c) - .002, "Close": c}, index=t)
    ny = m1.index.tz_convert("America/New_York"); rel = (ny.hour == 8) & (ny.minute == 30)
    m1.loc[rel, "Low"] -= 0.5                                                      # 発表の1分だけ50pips下へ飛ぶ
    d, fams = wl._bars(m1, "5min")
    nxt = (d.index + pd.Timedelta("5min")).tz_convert("America/New_York")
    near = (nxt.hour == 8) & ((nxt.minute == 25) | (nxt.minute == 30))
    assert d.ban.values[near].all() and all((np.asarray(f)[near] == 0).all() for f in fams.values())
    # 発表の1時間前に買い、損切りは飛んだ値で決済 (直す前は損切りの値ちょうど)
    s = np.where((nxt.hour == 7) & (nxt.minute == 30), 1, 0)
    ex = {"sl": 5.0, "hold": 24}
    new, old = zoo.trades(d, s, ex), zoo.trades(d.drop(columns=[x for x in d if x.startswith("ev_")]), s, ex)
    assert len(new) == len(old) > 50 and new.R.min() < -2 and old.R.min() > -1.5
    # 適当に入る: 合図が1つの時刻だけなら、比べる相手も同じ時刻・流れの向き
    got = []
    real = zoo.trades
    zoo.trades = lambda d_, rs, *a, **k: (got.append(rs.copy()), real(d_, rs, *a, **k))[1]
    try:
        combo = {"絞り込み": "流れ3日+半日", "時間帯": "いつでも"}
        s2 = np.where((nxt.hour == 7) & (nxt.minute == 0) & (np.arange(len(d)) % 7 == 0), d.flow.values, 0).astype(int)
        wl._random_R(d, s2, combo, ex, None, 3, 1)
    finally:
        zoo.trades = real
    for rs in got:
        i = rs != 0
        assert i.any() and set(nxt.hour[i]) == {7} and set(nxt.minute[i]) == {0} and (rs[i] == d.flow.values[i]).all()
    # 前の決まりの行は候補にしない。計算し直した行があればそちらだけを見る
    base = dict(key="a|b|c|d|e", n_year=100, R=.2, build=.2, check=.2, t_check=6.0, random_R=0.0, random_build=0.0, random_check=0.0, p_rand=.01, t_excess=6.0, candidate=True, sig_id="x")
    a = pd.DataFrame([base])
    assert len(wl.judge_all(a.assign(ver=np.nan))) == 0 and wl.n_candidates(a.assign(ver=2)) == 1
    assert wl.n_candidates(pd.concat([a.assign(ver=2), a.assign(ver=2, t_check=1.0, candidate=False)])) == 0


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
