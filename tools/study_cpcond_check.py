"""合格の線を越えた『1時間足・4時間足の形の抜け × 静か × 20日の流れに順 × 伸ばす』を壊しにいく。1つずつ持つ・5分足で値動きを追う。封印の前だけ (open と付けた時だけ、最後に1回だけ開ける)"""
import sys; sys.path[:0] = [".", "tools"]
import numpy as np, pandas as pd, study_cpcond as K
from fxpred import eurpaper as ep, lab_tests as lt
F, E = K.F, K.E; S = pd.Series; i_ = K.CN.index


class Mk:
    def __init__(s, p, tf, full=False):
        s.d5 = F.base(p, full); s.p, s.tf = p, tf; d = s.d = s.d5.resample(tf).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna(); per = s.per = K.TF[tf]; O, H, L, C = (d[k].values.astype(float) for k in ("Open", "High", "Low", "Close")); s.H, s.L, s.C, s.O = H, L, C, O
        pc = np.r_[O[0], C[:-1]]; tr = np.maximum(H, pc) - np.minimum(L, pc); s.A = np.maximum(S(tr).rolling(14, min_periods=1).mean().values, .03); s.vol = (S(tr).rolling(max(per, 5)).mean() / S(tr).rolling(max(20 * per, 60)).mean()).values; s.e20 = np.sign(S(C).ewm(span=max(20 * per, 20)).mean().diff(max(per, 1))).values
        s.px = [s.d5[k].values.astype(float) for k in ("Open", "High", "Low", "Close")]; s.T = d.index + pd.Timedelta(tf); s.h = s.T.tz_convert("Asia/Tokyo").hour.values; ev = []
        for sd in (1, -1):
            X = (O, H, L, C) if sd > 0 else (-O, -L, -H, -C)
            for w in (3, 6): ev += [(q[1], sd, int(q[0]), w) for q in K.find2(*X, s.A, w)]
        s.ev = pd.DataFrame(ev, columns=["i", "s", "k", "w"]).sort_values("i", kind="stable"); s.ev = s.ev[s.ev.i > 21 * per]

    def sig(s, kinds=None, quiet=.8, trend=1):
        e = s.ev if kinds is None else s.ev[s.ev.k.isin(kinds)]; k = np.ones(len(e), bool)
        if quiet: k &= s.vol[e.i] < quiet
        if trend: k &= e.s.values * s.e20[e.i] * trend > 0
        e = e[k].drop_duplicates("i"); return e.i.values, e.s.values

    def go(s, i, sd, lag=0, cost=None, ex=(1, 4, 2, 96), hours=None):
        k = np.ones(len(i), bool) if hours is None else np.isin(s.h[i], hours); i, sd = i[k], sd[k]; j = s.d5.index.searchsorted(s.T[i] + pd.Timedelta(minutes=lag)); m = j < len(s.d5) - 2; i, sd, j = i[m], sd[m], j[m]; n = int(pd.Timedelta(s.tf) / pd.Timedelta("5min")); sl, tr, be, h = ex
        R, X = ep.sim(*s.px, j, sd, s.A[i], sl, tr, be, h * n, n, (E.PAIRS[s.p][2] if cost is None else cost) / 100); m = np.isfinite(R); return pd.DataFrame({"t": s.d5.index[j[m]], "x": s.d5.index[X[m]], "s": sd[m], "R": R[m], "p": s.p, "tf": s.tf})


def w(r):
    if len(r) < 30: return f"{len(r)}回 (少ない)"
    y = r.t.dt.year; g = r.groupby(y).R.sum(); p = [r.R[(y >= a) & (y < b)].mean() for a, b in ((0, 2011), (2011, 2017), (2017, 2024))]; D = r.groupby(r.t.dt.floor("D")).R.sum(); return f"{len(r)}回 {r.R.mean():+.3f}R ({p[0]:+.2f}/{p[1]:+.2f}/{p[2]:+.2f}) 勝{(r.R > 0).mean():.0%} t{E.tt(r.R):.1f} (日でまとめ {E.tt(D):.1f}) 年{(g > 0).sum()}/{len(g)}"


if __name__ == "__main__":
    M = {(p, t): Mk(p, t) for p in E.PAIRS for t in ("1h", "4h")}; al = lambda f, tfs=("1h", "4h"): pd.concat([f(m) for (p, t), m in M.items() if t in tfs]).sort_values("t"); g = np.random.default_rng(0)
    for tfs in (("1h", "4h"), ("1h",), ("4h",)):
        print("\n###", "+".join(tfs)); b = al(lambda m: m.go(*m.sig()), tfs); print("- 基本 (静か・流れに順):", w(b)); [print(f"  - {E.PAIRS[p][0]}:", w(b[b.p == p])) for p in E.PAIRS]; print("- 買い:", w(b[b.s > 0]), "| 売り:", w(b[b.s < 0]))
        print("- 15分遅れ:", w(al(lambda m: m.go(*m.sig(), lag=15), tfs)), "| 60分遅れ:", w(al(lambda m: m.go(*m.sig(), lag=60), tfs))); print("- 費用2倍:", w(al(lambda m: m.go(*m.sig(), cost=2 * E.PAIRS[m.p][2]), tfs)))
        for n, q, t in (("静かだけ", .8, 0), ("流れに順だけ", 0, 1), ("条件なし", 0, 0), ("静か・流れに逆", .8, -1), ("線を 0.7", .7, 1), ("線を 0.9", .9, 1), ("線を 1.0", 1., 1)): print(f"- {n}:", w(al(lambda m: m.go(*m.sig(quiet=q, trend=t)), tfs)))
        for e in ((1, 4, 2, 48), (1, 3, 2, 96), (1.5, 4, 2, 96), (2, 6, 0, 96), (1, 6, 2, 192)): print(f"- 決済 {e}:", w(al(lambda m: m.go(*m.sig(), ex=e), tfs)))
        for n, k in (("反転の形", (0, 1, 2)), ("旗の形", (3, 4)), ("三角・箱", (5, 6, 7, 8))): print(f"- {n}:", w(al(lambda m: m.go(*m.sig(k)), tfs)))
        # 形が無い時: 同じ条件 (静か・流れに順) の足に、同じ時刻の割合・同じ回数で適当に入る
        rs = []
        for _ in range(40):
            o = []
            for (p, t), m in M.items():
                if t not in tfs: continue
                i, _s = m.sig(); ok = np.flatnonzero((m.vol < .8) & (np.arange(len(m.C)) > 21 * m.per) & (m.e20 != 0)); hc = S(m.h[i]).value_counts(); pick = np.sort(np.concatenate([g.choice(ok[m.h[ok] == h], min(n, (m.h[ok] == h).sum()), replace=False) for h, n in hc.items()])); o.append(m.go(pick, m.e20[pick].astype(int)))
            rs.append(pd.concat(o).R.mean())
        print(f"- 形なしで、同じ条件に適当に入る40回: 真ん中 {np.median(rs):+.3f}R・一番良い {max(rs):+.3f}R")
        def brk(m, n):
            hi, lo = S(m.H).rolling(n).max().shift().values, S(m.L).rolling(n).min().shift().values; u, d = m.C > hi, m.C < lo; u &= ~np.r_[False, u[:-1]]; d &= ~np.r_[False, d[:-1]]; s = np.where(u, 1, np.where(d, -1, 0)); i = np.flatnonzero((s != 0) & (m.vol < .8) & (s * m.e20 > 0) & (np.arange(len(s)) > 21 * m.per)); return i, s[i]
        for n in (10, 20, 55): print(f"- 形の代わりに {n}本の高安の抜け (同じ条件):", w(al(lambda m: m.go(*brk(m, n)), tfs)))
    b = al(lambda m: m.go(*m.sig(), lag=15)); R = b.R.values; c = R.cumsum(); print("\n15分遅れ・6本合計: 年", round(len(R) / 20), "回・年", round(R.sum() / 20, 1), "R・最大下落", round((np.maximum.accumulate(c) - c).max(), 1)); print("年ごと", b.groupby(b.t.dt.year).R.sum().round(0).astype(int).to_dict())
