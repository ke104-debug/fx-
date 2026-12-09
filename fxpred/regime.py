"""相場の状態 (荒れ / トレンド / 通常) を判定し、状態ごとに作戦を切り替えて運用する。

状態の定義 (結果を見る前に決めたもの):
  荒れ    : 直近24時間の値幅が2円以上、または値動きの大きさ (ATR) が普段 (20日平均) の1.8倍以上
  トレンド: 荒れではなく、20日平均線が5日間で1%以上動いている
  通常    : 上のどちらでもない (レンジになりやすい)
"""
import numpy as np
import pandas as pd

from . import portfolio as pf
from . import shock as sh
from . import strategies as st

NAMES = {"shock": "荒れ", "trend": "トレンド", "normal": "通常"}


def label(d: pd.DataFrame) -> pd.Series:
    rng24 = d.High.rolling(24).max() - d.Low.rolling(24).min()
    atr_ratio = d.atr / d.atr.rolling(480).mean()
    ema = d.Close.ewm(span=480).mean()
    slope = ema / ema.shift(120) - 1
    r = np.where((rng24 >= 2.0 * d.Close / 150) | (atr_ratio >= 1.8), "shock",
                 np.where(slope.abs() >= 0.01, "trend", "normal"))
    return pd.Series(r, d.index)


def prepare(d: pd.DataFrame) -> pd.DataFrame:
    h = st.indicators(d)
    h["trend_up"] = h.Close.ewm(span=480).mean().diff(24) > 0
    ev = st.events(h.index); pos = ev.searchsorted(h.index, side="right") - 1
    prev = pd.Series([ev[p] if p >= 0 else pd.NaT for p in pos], index=h.index)
    h["h_since_event"] = (h.index.to_series() - prev).dt.total_seconds() / 3600 - 1
    h["regime"] = label(h)
    # 東京時間 (0-6時UTC) の高値・安値を日ごとに事前計算 (東京レンジ作戦の高速化)
    tk = h[h.index.hour < 6]
    g = tk.groupby(tk.index.normalize())
    day = h.index.normalize()
    h["tk_hi"] = g.High.max().reindex(day).values
    h["tk_lo"] = g.Low.min().reindex(day).values
    h["tk_n"] = g.size().reindex(day).values
    return h


def all_trades(h: pd.DataFrame, diff=None) -> pd.DataFrame:
    """全作戦の取引を集め、入った時点の相場状態を付ける"""
    out = []
    for name, rule in pf.HOURLY.items():
        if name.startswith("H6"):
            continue
        _, tr = pf.run_hourly(h, rule, diff=diff)
        if len(tr):
            out.append(tr[["entry", "exit", "side", "R", "dist", "price"]].assign(作戦=name))
    t = sh.trend_aligned(h)
    if len(t):
        out.append(pd.DataFrame({"entry": t.入り, "exit": t.入り, "side": 0, "R": t.R, "dist": t.dist, "price": t.price,
                                 "作戦": "S 急変の反動(流れの方向)"}))
    a = pd.concat(out)
    reg = h.regime
    # 判定は入る直前の確定足で行う (未来を見ない)
    a["状態"] = [NAMES[reg.asof(e - pd.Timedelta(hours=1))] for e in a.entry]
    return a.sort_values("entry").reset_index(drop=True)


def by_regime(a: pd.DataFrame) -> pd.DataFrame:
    g = a.groupby(["作戦", "状態"]).R.agg(回数="size", 平均R="mean").round(2).unstack("状態")
    return g


def run_switching(a: pd.DataFrame, plan: dict, init=1_000_000) -> tuple[pd.Series, pd.DataFrame]:
    """plan = {(作戦, 状態): 1回のリスク}。該当する取引だけを複利で積み上げる"""
    t = a[[(s, r) in plan for s, r in zip(a.作戦, a.状態)]].copy()
    t["risk"] = [plan[(s, r)] for s, r in zip(t.作戦, t.状態)]
    eq, path = init, []
    for R, dist, px, f, ts in zip(t.R, t.dist, t.price, t.risk, t.entry):
        eq *= 1 + min(f, pf.MAX_LEV * dist / px) * R
        path.append((ts, eq))
    return pd.Series(dict(path)), t


def current_from_15m(d15: pd.DataFrame) -> str | None:
    """15分足から、いま確定している最後の1時間足の相場の状態 (shock/trend/normal)。足りなければ None"""
    h = d15[["Open", "High", "Low", "Close"]].resample("1h", label="left", closed="left").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    h = h[h.index + pd.Timedelta(hours=1) <= d15.index[-1] + pd.Timedelta(minutes=15)]     # 確定した1時間足だけ
    if len(h) < 600:
        return None
    c = h.Close
    tr = pd.concat([h.High - h.Low, (h.High - c.shift()).abs(), (h.Low - c.shift()).abs()], axis=1).max(axis=1)
    h["atr"] = tr.rolling(14).mean()
    return str(label(h).iat[-1])


def signal_note(key: str, d15: pd.DataFrame) -> str | None:
    """通知に添える1行: 今の相場の状態と、その状態でのこの作戦の23年の成績 (config/regime_stats.json)。
    2026-12-10 次の段階3: 状態で止めるのではなく、判断の材料として書く (止める決まりは検証で確かめたものだけ)"""
    import json
    import os
    r = current_from_15m(d15)
    if r is None:
        return None
    st = json.load(open(os.path.join(os.path.dirname(__file__), "..", "config", "regime_stats.json"))).get(key, {}).get(NAMES[r])
    if not st:
        return f"相場の状態: {NAMES[r]}"
    return (f"相場の状態: {NAMES[r]} (この作戦の23年でこの状態の時 平均 {st['R']:+.2f}R・勝率 {st['win']:.0%}・"
            f"2016年以降 {st['R_check']:+.2f}R・{st['n']}回)")
