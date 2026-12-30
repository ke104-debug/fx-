"""配分を自動で決める方式の前進検証 (2026-12-30 利用者『-3R 超えないように、自分で配分とか調整しろ』)。毎週、過去だけで決める。
1R = 資金の 0.5% (1回の損の上限)。1日の損は、今日の損 + 持っている取引の損 + 新しい1回 が 3R を超えないように入る前に量を減らす。data/m1 が要る"""
import sys; sys.path.insert(0, "."); sys.path.insert(0, "tools")
import numpy as np, pandas as pd, study_goal22 as g
T = g.T.copy(); T["R"] = T.R - np.where(T.k == "F買い", .7 / 15, np.where(T.k == "F売り", .4 / 15, 0)); T["s"] = np.where(T.k.str.startswith("F"), "F", "AB")
T = T.sort_values("day", kind="stable"); days = g.days; UNIT, DAY = .5, 3.
X = T.groupby(["day", "s"]).R.sum().unstack().reindex(days).fillna(0)
wk = np.asarray(days.to_period("W").astype("int64")); first = np.r_[True, wk[1:] != wk[:-1]]
def weights(mode):
    """日ごとの1回の張り (R 単位、上限1)。AB と F"""
    W = np.zeros((len(days), 2)); w = np.array([.364, .486]); x = X[["AB", "F"]].values
    for i in range(len(days)):
        if first[i] and i > 780 and mode != "now" and mode != "fixed":
            h, r = x[:i], x[max(0, i - 1305):i]; mu = np.maximum((h.mean(0) + r.mean(0)) / 2 - .5 * h.std(0) / np.sqrt(i), 0); v = h.var(0)
            k = mu / v                                   # 平均÷ばらつきの2乗 = 資金の伸びを一番にする向き
            n = k / k.max() if k.max() > 0 else np.array([0., 0.])
            if "vol" in mode: n = n * np.clip(h.std(0) / (x[max(0, i - 60):i].std(0) + 1e-9), .5, 1.)     # 最近荒れている作戦は減らす
            if "cut" in mode: z = x[max(0, i - 60):i].sum(0) - 60 * mu; n = np.where(z < -2 * np.sqrt(60 * v), n / 2, n)     # いつもの幅を外れて負けている作戦は半分
            w = w + np.clip(n - w, -.2, .2)               # 1週間に動かすのは 0.2R まで
        W[i] = {"now": [.728, .486], "fixed": [.364, 1.]}.get(mode, w)
    return pd.DataFrame(W, index=days, columns=["AB", "F"])
def run(W, guard=True, cut=1.):
    q = T[["day", "s", "k", "R"]].copy(); q["R"] -= (1 - cut) * q.groupby("k").R.transform("mean"); q["w"] = [W.at[d, s] if d in W.index else 0 for d, s in zip(q.day, q.s)]
    out, skipped = {}, 0
    for d, z in q.groupby("day", sort=False):
        tot = 0.
        for r, w in zip(z.R.values, z.w.values):
            if guard: ww = min(w, max(0., DAY + min(tot, 0.) - .4)); skipped += ww < w; w = ww    # .4R は同時に持っている分と滑りの余裕
            tot += r * w
        out[d] = tot
    s = pd.Series(out).reindex(days).fillna(0); return s, skipped
def rep(n, s):
    p = s * UNIT / 100; e = np.log1p(p).cumsum(); sh = lambda v: v.mean() / v.std() * 261 ** .5; mo = p.resample("MS").sum(); yr = p.groupby(p.index.year).sum()
    print(f"{n:24s} シャープ比 〜15 {sh(p['2007':'2015']):.2f} | 16〜21 {sh(p['2016':'2021']):.2f} | 22〜 {sh(p['2022':]):.2f}  年{np.expm1(e['2007':].diff().sum() / (len(p['2007':]) / 261)):+.1%} 最大下落{1 - np.exp((e - e.cummax()).min()):.0%} 1日の最悪 {s.min():+.2f}R 赤字の月{(mo['2007':] < 0).mean():.0%} 赤字の年{(yr[yr.index >= 2007] < 0).sum()}/{(yr.index >= 2007).sum()}")
if __name__ == "__main__":
    for n, m in (("今の配分 (上限なし)", "now"), ("固定 AB .364R・F 1R", "fixed"), ("自動", "auto"), ("自動+荒れたら減らす", "auto vol"), ("自動+不調なら半分", "auto cut"), ("自動+両方", "auto vol cut")):
        W = weights(m); s, k = run(W, guard=m != "now"); rep(n, s); print("    減らした・見送った回数", k, "張り 平均", W["2007":].mean().round(2).to_dict(), "最後", W.iloc[-1].round(2).to_dict())
    s, _ = run(weights("auto"), cut=.6); rep("自動 (力が6割に落ちた時)", s)
