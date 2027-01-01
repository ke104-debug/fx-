"""ユーロ円2つ・ドル円1つの作戦を、紙の上だけで記録する (2027-01-01 利用者『ユーロ円、ユーロドルも今後取引する手筈』。研究 reports/eur_study.md)
入り方は確定した1時間足、値動きは15分足で追い、1時間ごとに損切りを引き上げる。日本時間 10時〜翌1時に出た合図だけ。1つずつ。
費用 (往復・滑り込み) ユーロ円 1.0pips・ドル円 0.5pips。通知・売買はしない。evolve.yml の中で平日の毎朝動く。AI は使わない"""
import os

import numpy as np
import pandas as pd

from . import jlog

LOG = os.path.join(os.path.dirname(__file__), "..", "journal", "eur_paper.csv")
START = pd.Timestamp("2027-01-01", tz="UTC")
COLS = ["id", "name", "time_utc", "exit_utc", "side", "R", "risk_pips", "price"]
PLANS = {"EJ1": dict(name="ユーロ円 1時間足55本の抜け", sym="EURJPY=X", how="抜け", sl=2., trail=3., be=0., cost=1.),
         "EJ2": dict(name="ユーロ円 1時間足MACDの0越え", sym="EURJPY=X", how="MACD", sl=1., trail=4., be=2., cost=1.),
         "UJ1": dict(name="ドル円 A部の形を1時間足で", sym="USDJPY=X", how="転換ライン", sl=1., trail=4., be=2., cost=.5)}


def sim(O, H, L, C, ei, side, atr, sl, trail, be, hold, step, cost):
    """ei: 入る15分足の番号。損切りは毎足で確かめ、建値・追いかけは step 本ごとに更新。1つずつ。戻り値 R・出た足 (まだ終わっていない・入らなかったものは nan)"""
    R, X, free, n = np.full(len(ei), np.nan), np.zeros(len(ei), np.int64), -1, len(O)
    for q in range(len(ei)):
        i, s, a = ei[q], side[q], atr[q]
        if i <= free or i >= n - 1:
            continue
        e = O[i]; stop = e - s * sl * a; best = e; nb = e; j = i
        while True:
            if (s == 1 and L[j] <= stop) or (s == -1 and H[j] >= stop):
                px = O[j] if (s == 1 and O[j] < stop) or (s == -1 and O[j] > stop) else stop
                break
            if j - i + 1 >= hold:
                px = C[j]; break
            if j >= n - 1:                       # まだ持っている
                px = np.nan; break
            nb = max(nb, H[j]) if s == 1 else min(nb, L[j])
            if (j - i + 1) % step == 0:
                best = nb
                if be > 0 and s * (best - e) >= be * a:
                    stop = max(stop, e) if s == 1 else min(stop, e)
                if trail > 0:
                    stop = max(stop, best - trail * a) if s == 1 else min(stop, best + trail * a)
            j += 1
        R[q] = (s * (px - e) - cost) / (sl * a); X[q] = j; free = j
    return R, X


def signal(d, how):
    c = d.Close
    if how == "MACD":
        x = d.mh
        return np.where((x > 0) & (x.shift() <= 0), 1, np.where((x < 0) & (x.shift() >= 0), -1, 0))
    if how == "抜け":
        u, v = c > d.High.rolling(55).max().shift(), c < d.Low.rolling(55).min().shift()
        return np.where(u & ~u.shift(fill_value=False), 1, np.where(v & ~v.shift(fill_value=False), -1, 0))
    from . import flowtiming as ft
    return ft.trendline_signal(d, w=3, maxd=30, big=3 * 24 / 96, mid=.5 * 24 / 96)      # 流れ 3日 + 半日 (1時間足の本数で)


def trades(raw, p, warm=600):
    """raw: 確定した15分足"""
    from . import explore as ex
    h = raw.resample("1h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    h = h[h.index + pd.Timedelta("1h") <= raw.index[-1] + pd.Timedelta("15min")]
    d = ex.bars(tf=None, src=h); d = d[d.atr > 0]
    A, T = np.maximum(d.atr.values, .05), d.index + pd.Timedelta("1h")
    hr = T.tz_convert("Asia/Tokyo").hour.values; s = np.asarray(signal(d, p["how"]))
    k = np.flatnonzero((s != 0) & ((hr >= 10) | (hr < 1)) & (np.arange(len(s)) >= warm))
    i = raw.index.searchsorted(T[k]); ok = i < len(raw) - 1
    ok[ok] &= (raw.index[i[ok]] - T[k][ok]) <= pd.Timedelta("2h"); k, i = k[ok], i[ok]
    px = [raw[c].values.astype(float) for c in ("Open", "High", "Low", "Close")]
    R, X = sim(*px, i, s[k], A[k], p["sl"], p["trail"], p["be"], 96, 4, p["cost"] / 100)
    m = np.isfinite(R)
    return pd.DataFrame({"t": raw.index[i[m]], "x": raw.index[X[m]], "side": s[k[m]], "R": R[m], "risk": p["sl"] * A[k[m]] * 100, "price": px[0][i[m]]})


def fetch(sym):
    from .quick import chart
    r = chart("15m", "60d", sym); q = r["indicators"]["quote"][0]
    d = pd.DataFrame({c: q[c.lower()] for c in ("Open", "High", "Low", "Close")}, index=pd.to_datetime(r["timestamp"], unit="s", utc=True)).astype(float).dropna()
    d = d[~d.index.duplicated()].sort_index()
    return d[d.index + pd.Timedelta("15min") <= pd.Timestamp.now(tz="UTC")]


def main(get=fetch):
    old = pd.read_csv(LOG) if os.path.exists(LOG) else pd.DataFrame(columns=COLS)
    bars, add, bad = {}, [], []
    from .cutoff import ended
    off = ended()
    for k, p in PLANS.items():
        if k in off:                            # 打ち切りの線に当たった (fxpred/cutoff.py)
            continue
        try:
            if p["sym"] not in bars:
                bars[p["sym"]] = get(p["sym"])
            t = trades(bars[p["sym"]], p)
        except Exception as e:
            bad.append(f"{k}: {type(e).__name__} {e}"); continue
        last = pd.Timestamp(old[old.id == k].exit_utc.max(), tz="UTC") if (old.id == k).any() else START
        for r in t[t.t > last].itertuples():
            add.append([k, p["name"], f"{r.t:%Y-%m-%d %H:%M}", f"{r.x:%Y-%m-%d %H:%M}", int(r.side), round(r.R, 3), round(r.risk, 1), round(r.price, 3)])
    if add:
        jlog.append(LOG, pd.DataFrame(add, columns=COLS))
    print("ユーロの紙の記録", len(add), "件", {s: len(b) for s, b in bars.items()})
    if bad:
        raise SystemExit("ユーロの紙の記録に失敗: " + " / ".join(bad))
    return len(add)


if __name__ == "__main__":
    main()
