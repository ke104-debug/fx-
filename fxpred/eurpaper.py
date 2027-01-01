"""1時間足の3つ (ユーロ円2つ・ドル円1つ) と、朝の形の5つ (2027-01-01 reports/forms_study.md)・組み合わせの5つ (2027-01-02 reports/combos_study.md) を、紙の上だけで記録する (2027-01-01 利用者『ユーロ円、ユーロドルも今後取引する手筈』。研究 reports/eur_study.md)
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


# 朝の形 (2027-01-01 利用者『期待値が高いものを徹底的に洗い出してみて』)。合図の確定から15分遅れて入る (研究で遅れに弱いとわかったため、実際に近い形で数える)
_M = dict(sl=1., tp=2., trail=0., be=0., hold=768)
PLANS.update({"M9U": dict(name="朝9時 早朝の動きに逆らう ドル円", sym="USDJPY=X", how="朝9時", tf="4h", warm=30, cost=.5, **_M),
              "M9E": dict(name="朝9時 早朝の動きに逆らう ユーロドル", sym="EURUSD=X", how="朝9時", tf="4h", warm=30, cost=.8, **_M),
              "M9J": dict(name="朝9時 早朝の動きに逆らう ユーロ円", sym="EURJPY=X", how="朝9時", tf="4h", warm=30, cost=1., **_M),
              "MF": dict(name="朝8-10時 だましの後に付く ドル円", sym="USDJPY=X", how="だまし", tf="15min", warm=100, cost=.5, sl=1., tp=0., trail=4., be=2., hold=96),
              "MN": dict(name="朝8-10時 縮み抜けに逆らう ドル円", sym="USDJPY=X", how="縮み", tf="1h", warm=600, cost=.5, sl=2., tp=0., trail=0., be=0., hold=48)})

# 組み合わせ (2027-01-02 利用者『トンカチや、何かしらの組み合わせでのパターンの調査がいる』。reports/combos_study.md)。同じく15分遅れて入る
_C = dict(how="雲+SMA20", tf="30min", warm=150, hours=range(10, 15), sl=1., tp=0., trail=4., be=2., hold=192, step=2)
PLANS.update({"CKU": dict(name="昼の雲抜け+SMA20 ドル円", sym="USDJPY=X", cost=.5, **_C),
              "CKJ": dict(name="昼の雲抜け+SMA20 ユーロ円", sym="EURJPY=X", cost=1., **_C),
              "CKE": dict(name="昼の雲抜け+SMA20 ユーロドル", sym="EURUSD=X", cost=.8, **_C),
              "CM": dict(name="昼のMACD+RSI50割れで売り ドル円", sym="USDJPY=X", how="MACD+RSI売り", tf="30min", warm=150, hours=range(10, 15), cost=.5, sl=1., tp=2., trail=0., be=0., hold=96),
              "CS": dict(name="縮み抜け+ストキャスに逆らう ドル円", sym="USDJPY=X", how="縮み+ストキャス", tf="1h", warm=600, hours=range(24), cost=.5, sl=1.5, tp=1.5, trail=0., be=0., hold=96)})


def _both(a, b):
    """2つの部品が3本以内にそろった最初の足"""
    n = lambda x: pd.Series(np.asarray(x, float)).rolling(3, min_periods=1).max().values > 0
    k = n(a) & n(b); return k & ~np.r_[False, k[:-1]]


def combo(d, how, per):
    """組み合わせの合図 (+1 買い・-1 売り)"""
    O, H, L, C = d.Open, d.High, d.Low, d.Close; cr = lambda v: ((v > 0) & (v.shift() <= 0)).values
    if how == "雲+SMA20":
        m = lambda w: (H.rolling(w).max() + L.rolling(w).min()) / 2; a, b = ((m(9) + m(26)) / 2).shift(26), m(52).shift(26); s = C.rolling(20).mean()
        return np.where(_both(cr(C - np.fmax(a, b)), cr(C - s)), 1, np.where(_both(cr(np.fmin(a, b) - C), cr(s - C)), -1, 0))
    if how == "MACD+RSI売り":
        u = C.diff(); r = 100 - 100 / (1 + u.clip(lower=0).ewm(alpha=1 / 14).mean() / (-u.clip(upper=0)).ewm(alpha=1 / 14).mean()); m = C.ewm(span=12).mean() - C.ewm(span=26).mean()
        return np.where(_both(cr(50 - r), cr(m.ewm(span=9).mean() - m)), -1, 0)
    r = (H - L).clip(lower=1e-9); nr = r.shift() <= r.rolling(7).min().shift(); hh, ll = H.rolling(14).max(), L.rolling(14).min(); k = ((C - ll) / (hh - ll).clip(lower=1e-9)).rolling(3).mean(); k2 = k.rolling(3).mean()
    up = _both(nr & (C > H.shift()) & (C > O), cr(k - k2) & (k < .25).values); dn = _both(nr & (C < L.shift()) & (C < O), cr(k2 - k) & (k > .75).values)
    t = np.sign(C.ewm(span=20 * per).mean().diff(per).fillna(0)).values
    return np.where(up & (t < 0), -1, np.where(dn & (t > 0), 1, 0))      # 抜けに逆らい、20日の流れの側へ


def morning(d, how, per):
    """朝の形の合図 (+1 買い・-1 売り)。d は確定した足"""
    O, H, L, C = d.Open, d.High, d.Low, d.Close; C1 = C.shift()
    if how == "朝9時":             # 5〜9時の足 (UTC 20〜24時) が 50銭・50pips刻みの線をまたぐくらい動いたら、逆向き
        up, dn = np.floor(C * 2) > np.floor(C1 * 2), np.ceil(C * 2) < np.ceil(C1 * 2)
        return np.where(up, -1, np.where(dn, 1, 0))
    if how == "だまし":            # 直近20本の安値を割って戻した陽線 → 買い (売りは逆)
        lo, hi = L.rolling(20).min().shift(), H.rolling(20).max().shift()
        return np.where((L < lo) & (C > lo) & (C > O), 1, np.where((H > hi) & (C < hi) & (C < O), -1, 0))
    r = (H - L).clip(lower=1e-9); nr = (r.shift() <= (H - L).rolling(7).min().shift()); e = C.ewm(span=20 * per).mean(); t = np.sign(e.diff(per).fillna(0))
    return np.where(nr & (C > H.shift()) & (C > O) & (t < 0), -1, np.where(nr & (C < L.shift()) & (C < O) & (t > 0), 1, 0))      # 縮んだ次の抜けに、20日の流れの側へ逆らう


def morning_trades(raw, p):
    per = {"15min": 96, "30min": 48, "1h": 24, "4h": 6}[p["tf"]]; w = pd.Timedelta(p["tf"])
    d = raw if p["tf"] == "15min" else raw.resample(p["tf"]).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    d = d[d.index + w <= raw.index[-1] + pd.Timedelta("15min")]; pc = d.Close.shift().fillna(d.Open)
    A = np.maximum((np.maximum(d.High, pc) - np.minimum(d.Low, pc)).rolling(14, min_periods=1).mean().values, .03)
    T = d.index + w; hr = T.tz_convert("Asia/Tokyo").hour.values; s = combo(d, p["how"], per) if "hours" in p else morning(d, p["how"], per)
    k = np.flatnonzero((s != 0) & (np.isin(hr, list(p["hours"])) if "hours" in p else (hr == 9) if p["how"] == "朝9時" else (hr >= 8) & (hr < 10)) & (np.arange(len(s)) >= p["warm"]))
    t = T[k] + pd.Timedelta("15min"); i = raw.index.searchsorted(t); ok = i < len(raw) - 1; ok[ok] &= (raw.index[i[ok]] - t[ok]) <= pd.Timedelta("2h"); k, i = k[ok], i[ok]
    px = [raw[c].values.astype(float) for c in ("Open", "High", "Low", "Close")]
    R, X = sim(*px, i, s[k], A[k], p["sl"], p["trail"], p["be"], p["hold"], p.get("step", 1), p["cost"] / 100, p["tp"]); m = np.isfinite(R)
    return pd.DataFrame({"t": raw.index[i[m]], "x": raw.index[X[m]], "side": s[k[m]], "R": R[m], "risk": p["sl"] * A[k[m]] * 100, "price": px[0][i[m]]})


def sim(O, H, L, C, ei, side, atr, sl, trail, be, hold, step, cost, tp=0.):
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
            if tp > 0 and ((s == 1 and H[j] >= e + tp * a) or (s == -1 and L[j] <= e - tp * a)):
                px = e + s * tp * a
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
    if "tf" in p:
        return morning_trades(raw, p)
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
    d = d[~d.index.duplicated()].sort_index() * (100 if sym == "EURUSD=X" else 1)      # ユーロドルは 1pip = 0.01 にそろえる
    k = d.index.tz_convert("America/New_York"); d = d[~((k.dayofweek == 5) | ((k.dayofweek == 4) & (k.hour >= 17)) | ((k.dayofweek == 6) & (k.hour < 17)))]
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
