"""study_combos.py で残った組み合わせを種類ごとに1つ選び、15分足で追い直して壊しにいく (2004〜2023年だけ)"""
import sys; sys.path[:0] = [".", "tools"]
import numpy as np, pandas as pd, study_combos as K
from fxpred import eurpaper as ep, gotobi_live as gl
F, E = K.F, K.E; Q = {}; G = {}; X = {"五分": (1.5, 1.5, 0, 0, 24), "伸ばす": (1, 0, 4, 2, 96), "損1利2": (1, 2, 0, 0, 48)}
C = {"雲抜け+SMA20 (昼)": ("30min", "一目の雲の上抜け", "SMA20上抜け", 1, "両方", 2, -1, "伸ばす"), "雲抜け+RSI50 (昼)": ("30min", "一目の雲の上抜け", "RSI50上抜け", 1, "両方", 2, -1, "伸ばす"), "雲抜けだけ (昼)": ("30min", "一目の雲の上抜け", None, 1, "両方", 2, -1, "伸ばす"),
     "MACDデッドクロス+RSI50割れで売り (昼)": ("30min", "RSI50上抜け", "MACDゴールデンクロス", 1, "売り", 2, -1, "損1利2"), "全戻しの陰線 30分": ("30min", "全戻しの陽線", None, 1, "売り", 0, -1, "五分"), "全戻しの陰線 1時間": ("1h", "全戻しの陽線", None, 1, "売り", 0, -1, "五分"), "全戻しの陽線 1時間": ("1h", "全戻しの陽線", None, 1, "買い", 0, -1, "五分"),
     "ボックス抜け+SMA20": ("1h", "SMA20上抜け", "ボックスの上抜け", 1, "両方", 0, -1, "五分"), "縮み抜け+ストキャスに逆らう": ("1h", "縮みの後の上抜け", "ストキャス20から上向き", -1, "両方", 0, 0, "五分"),
     "トンカチ+首吊り 15分": ("15min", "トンカチ (下げた後・長い上ひげ)", None, 1, "両方", 0, -1, "五分"), "トンカチ+首吊り 30分": ("30min", "トンカチ (下げた後・長い上ひげ)", None, 1, "両方", 0, -1, "五分"), "トンカチ 30分・8-10時": ("30min", "トンカチ (下げた後・長い上ひげ)", None, 1, "両方", 1, -1, "五分"),
     "画像の流れ星で売り 1時間": ("1h", "カラカサ (下げた後・長い下ひげ)", None, 1, "売り", 0, -1, "五分")}
def prep(p, tf):
    if (p, tf) not in Q: q = Q[p, tf] = F.prepare(F.base(p), tf, pip=E.PAIRS[p][2]); q["N"] = [{k: K.near(v) for k, v in q["F"][j].items()} for j in (0, 1)]; d = q["d"]; pc = d.Close.shift().fillna(d.Open); q["A"] = np.maximum((np.maximum(d.High, pc) - np.minimum(d.Low, pc)).rolling(14, min_periods=1).mean().values, .03)
    return Q[p, tf]
def gt(t):
    d = t.tz_convert("Asia/Tokyo").tz_localize(None).normalize()
    for v in d.unique():
        if v not in G: G[v] = bool(gl.is_gotobi(v))
    return np.array([G[v] for v in d])
def go(c, p="USDJPY", lag=0, cost=None, gtb=None):
    tf, a, b, way, sides, t, cx, x = c; q = prep(p, tf); ix, sd = K.sig(q, a, b, way, sides, q["N"]); ok = q["T"][t, ix].copy()
    if cx >= 0: ok &= np.where(sd == 0, q["M"][0][cx, ix], q["M"][1][cx, ix])
    T = q["d"].index[ix] + pd.Timedelta(tf)
    if gtb is not None: ok &= gt(T) == gtb
    ix, sd, T = ix[ok], sd[ok], T[ok]; r = F.base(p); px = [r[k].values.astype(float) for k in ("Open", "High", "Low", "Close")]; i = r.index.searchsorted(T + pd.Timedelta(minutes=lag)); m = i < len(r) - 2; i, ix, sd = i[m], ix[m], sd[m]
    sl, tp, tr, be, h = X[x]; n = int(pd.Timedelta(tf) / pd.Timedelta("5min")); R, _ = ep.sim(*px, i, 1 - 2 * sd, q["A"][ix], sl, tr, be, h * n, n, (E.PAIRS[p][2] if cost is None else cost) / 100, tp); k = np.isfinite(R); return pd.DataFrame({"t": r.index[i[k]], "s": 1 - 2 * sd[k], "R": R[k]})
def w(r):
    if len(r) < 30: return f"{len(r)}回 (少ない)"
    y = r.t.dt.year; g = r.groupby(y).R.sum(); p = [r.R[(y >= a) & (y < b)].mean() for a, b in ((0, 2011), (2011, 2017), (2017, 2024))]; return f"{len(r)}回 {r.R.mean():+.3f}R ({p[0]:+.2f}/{p[1]:+.2f}/{p[2]:+.2f}) 勝{(r.R > 0).mean():.1%} t{E.tt(r.R):.1f} 年{(g > 0).sum()}/{len(g)}"
if __name__ == "__main__":
    for n, c in C.items():
        b = go(c); print(f"\n### {n}\n- 基本: {w(b)}\n- 買い {w(b[b.s > 0])} | 売り {w(b[b.s < 0])}\n- 15分遅れ: {w(go(c, lag=15))}\n- 30分遅れ: {w(go(c, lag=30))}\n- 費用なし: {w(go(c, cost=0))}\n- 費用1pips: {w(go(c, cost=1.))}\n- 五十日を除く: {w(go(c, gtb=False))}\n- ユーロ円: {w(go(c, 'EURJPY'))} | 15分遅れ {go(c, 'EURJPY', 15).R.mean():+.3f}R\n- ユーロドル: {w(go(c, 'EURUSD'))} | 15分遅れ {go(c, 'EURUSD', 15).R.mean():+.3f}R")
