"""study_forms.py の上位を、種類ごとに1つ選んで壊しにいく (2004〜2023年だけ)"""
import sys; sys.path[:0] = [".", "tools"]
import numpy as np, pandas as pd, study_forms as F
ex = list(F.EX); tt = F.E.tt
PICK = {"①朝の抜けに逆らう": ("15min", "20本高値の抜け", -1, "両方", 1, -1, 4), "②朝のだましに付く": ("15min", "20本安値のだまし", 1, "両方", 1, -1, 1), "③朝の大台の抜けに逆らう": ("4h", "大台 (50銭) の上抜け", -1, "両方", 1, -1, 2),
        "④朝の縮み抜けに逆らう・流れ順": ("1h", "縮みの後の抜け", -1, "両方", 1, 0, 4), "⑤昼の安値割れで売り": ("15min", "20本高値の抜け", 1, "売り", 2, 4, 4), "⑥昼の大陰線で売り・流れ順": ("1h", "大きい足", 1, "売り", 2, 0, 0),
        "⑦金曜の上抜けで売り・流れ順": ("15min", "20本高値の抜け", -1, "売り", 10, 0, 4), "⑧とても大きい足・流れ順・端へ": ("1h", "とても大きい足", 1, "両方", 0, 0, 0)}
Q = {}


def prep(p, tf, **k):
    key = (p, tf, tuple(sorted(k.items())))
    if key not in Q: Q[key] = F.prepare(F.base(p), tf, **k)
    return Q[key]


def go(c, p="USDJPY", mask=None, **k):
    tf, form, way, sides, t, a, e = c; q = prep(p, tf, **k); ix, sd, M, T = F.signals(q, form, way, sides); ok = T[t] & (M[a] if a >= 0 else True)
    if mask is not None: ok &= mask(q["d"].index[ix] + pd.Timedelta(tf))
    free, r = -1, []
    for i, s in zip(ix[ok], sd[ok]):
        if i < free or not np.isfinite(q["R"][e, s, i]): continue
        free = q["X"][e, s, i]; r.append((q["d"].index[i], 1 - 2 * s, q["R"][e, s, i], q["B"][e, s, i]))
    return pd.DataFrame(r, columns=["t", "s", "R", "B"])


def w(r):
    if len(r) < 30: return f"{len(r)}回 (少ない)"
    y = r.t.dt.year; g = r.groupby(y).R.sum(); p = [r.R[(y >= a) & (y < b)].mean() for a, b in ((0, 2011), (2011, 2017), (2017, 2024))]
    return f"{len(r)}回 {r.R.mean():+.3f}R ({p[0]:+.2f}/{p[1]:+.2f}/{p[2]:+.2f}) 勝{(r.R > 0).mean():.0%} t{tt(r.R):.1f} 年{(g > 0).sum()}/{len(g)}"


if __name__ == "__main__":
    from fxpred import gotobi_live as gl
    J = lambda x: x.tz_convert("Asia/Tokyo"); G = {}
    def goto(x):
        d = J(x).tz_localize(None).normalize()
        for v in d.unique():
            if v not in G: G[v] = bool(gl.is_gotobi(v))
        return np.array([G[v] for v in d])
    B = {}
    for n, c in PICK.items():
        b = B[n] = go(c); print(f"\n### {n}: {c[0]}・{c[1]}・{'付く' if c[2] > 0 else '逆らう'}・{c[3]}・{F.TIME[c[4]]}・{F.CTX[c[5]] if c[5] >= 0 else '場面なし'}・{ex[c[6]]}")
        print("- 基本:", w(b), f"・同じ時刻に適当に入る {b.B.mean():+.3f}R"); print("- 買い:", w(b[b.s > 0]) if (b.s > 0).sum() > 30 else "なし"); print("- 売り:", w(b[b.s < 0]))
        print("- 五十日を除く:", w(go(c, mask=lambda x: ~goto(x)))); print("- 五十日だけ:", w(go(c, mask=goto)))
        if c[4] == 1: print("- 確定が 8時台:", w(go(c, mask=lambda x: J(x).hour == 8)), "| 9時台:", w(go(c, mask=lambda x: J(x).hour == 9)))
        print("- 費用 1pips:", w(go(c, pip=1.)), "| 2pips:", w(go(c, pip=2.))); print("- 1本遅れ:", w(go(c, delay=1)))
        for p in ("EURJPY", "EURUSD"): print(f"- {F.E.PAIRS[p][0]}:", w(go(c, p, pip=F.E.PAIRS[p][2])))
        print("- 決済を変える:", " / ".join(f"{k[:8]} {go(c[:6] + (i,)).R.mean():+.3f}" for i, k in enumerate(ex)))
        R = b.R.values; cu = R.cumsum(); print(f"- 1年 {len(b) / 20:.0f}回・年の合計 {b.R.sum() / 20:+.1f}R・最大下落 {(cu - np.maximum.accumulate(cu)).min():.0f}R")
    idx = pd.date_range("2004-03-01", "2023-12-29", freq="D", tz="UTC"); D = pd.DataFrame({n[:1]: b.groupby(b.t.dt.floor("D")).R.sum().reindex(idx).fillna(0) for n, b in B.items()}); print("\n日ごとの相関\n", D.corr().round(2).to_string())
