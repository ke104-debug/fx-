"""2027-01-02 利用者『酒田五法とは。これ調査pls』。結果 reports/sakata_study.md。3通貨 2004〜2023年 (2024年からは封印)。決め方は結果を見る前に固定
的中 = 損切り・利確とも 1.5A・24本まで (癖が無ければ約50%)。伸ばす = 損1A・2Aで建値・4Aで追う・96本。費用込み。比べる相手 = 同じ時刻・同じ向きの全部の足の平均
場所: 安値圏 = 直近60本の値幅の下3分の1・高値圏 = 上3分の1 (形の始まる前の足で見る)
三空: FX は窓がほとんど開かないので、『2本前の高値より今の安値が上』が3本続いた所で代える (本物の窓の三空も数える)"""
import sys; sys.path[:0] = [".", "tools"]
import numpy as np, pandas as pd, study_forms as F, study_chartpatterns as CP
from study_chartpatterns_show import Z
E = F.E; TF = ["5min", "15min", "30min", "1h", "4h", "1D"]; X = {"五分": (1.5, 1.5, 0, 0, 24), "伸ばす": (1, 0, 4, 2, 96)}


def forms(O, H, L, C, A):
    """買い側。売り側は上下を裏返して呼ぶ。名前 = (買いの名前, 売りの名前)"""
    S = pd.Series; s = lambda v, k=1: np.r_[np.full(k, np.nan), v[:-k]]; b, r = np.abs(C - O), np.maximum(H - L, 1e-9); up = C > O; uw = H - np.maximum(O, C); f = {}
    hi, lo = S(H).rolling(60).max().values, S(L).rolling(60).min().values; pos = (C - lo) / np.maximum(hi - lo, 1e-9); low = lambda k: s(pos, k) < 1 / 3
    O1, C1, O2, C2, b1, b2 = s(O), s(C), s(O, 2), s(C, 2), s(b), s(b, 2); n = len(C); z = {i: np.zeros(n, bool) for i in (1, 2)}
    for w in (3, 6):
        for q in CP.find(O, H, L, C, A, w):
            if q[0] in z: z[q[0]][q[1]] = True
    f["三山 逆三尊", "三山 三尊"] = z[2]; f["三山 三点底", "三山 三点天井"] = z[1]
    star = (C2 < O2) & (b2 > .6 * A) & (b1 < .3 * A) & up & (b > .4 * A) & (C > (O2 + C2) / 2); f["三川 明けの明星", "三川 宵の明星"] = star; f["三川 明けの明星 (安値圏)", "三川 宵の明星 (高値圏)"] = star & low(1)
    three = up & (C1 > O1) & (C2 > O2) & (C > C1) & (C1 > C2) & (np.minimum(np.minimum(b, b1), b2) > .3 * A); f["三兵 赤三兵", "三兵 黒三兵"] = three; f["三兵 赤三兵 (安値圏から)", "三兵 黒三兵 (高値圏から)"] = three & low(3)
    weak = up & (C1 > O1) & (C2 > O2) & (C > C1) & (C1 > C2) & (b2 > .5 * A) & (b < b1) & (b1 < b2) & (uw > .3 * r); f["三兵 先詰まりの黒 → 逆に買い", "三兵 先詰まりの赤 → 逆に売り"] = None, weak & (pos > 2 / 3)
    o4, c4, h4, l4 = s(O, 4), s(C, 4), s(H, 4), s(L, 4); mxh, mnl = S(H).rolling(3).max().shift().values, S(L).rolling(3).min().shift().values
    f["三法 上げ三法", "三法 下げ三法"] = (c4 - o4 > .8 * A) & (mxh <= h4) & (mnl >= l4) & (C1 < c4) & up & (b > .5 * A) & (C > c4)
    gap = L > s(H, 2); g3 = gap & (s(gap.astype(float)) > 0) & (s(gap.astype(float), 2) > 0); g3 &= ~(s(g3.astype(float)) > 0); f["三空 叩き込み → 買い", "三空 踏み上げ → 売り"] = None, g3
    wg = L > s(H); cnt = S(wg.astype(float)).rolling(12, min_periods=1).sum().values; f["三空 本物の窓3つ・叩き込み → 買い", "三空 本物の窓3つ・踏み上げ → 売り"] = None, wg & (cnt == 3)
    return f


def one(p, tf):
    d = F.base(p); g = d.resample("1D", offset="22h") if tf == "1D" else d.resample(tf); d = d if tf == "5min" else g.agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    O, H, L, C = (d[k].values.astype(float) for k in ("Open", "High", "Low", "Close")); pc = np.r_[O[0], C[:-1]]; A = np.maximum(pd.Series(np.maximum(H, pc) - np.minimum(L, pc)).rolling(14, min_periods=1).mean().values, .03)
    cost = np.full(len(C), E.PAIRS[p][2] / 100); a, b = forms(O, H, L, C, A), forms(-O, -L, -H, -C, A); out = []; h = d.index.hour; Rs = {(e, s): F.outcomes(O, H, L, C, A, s, *map(float, v[:4]), v[4], cost)[0] for e, v in X.items() for s in (1, -1)}
    for (nb, ns) in a:
        # 逆張りの形 (タプル) は、裏返した足で見つけたものが買いになる
        mb, ms = (b[nb, ns][1], a[nb, ns][1]) if isinstance(a[nb, ns], tuple) else (a[nb, ns], b[nb, ns])
        for nm, m, s in ((nb, mb, 1), (ns, ms, -1)):
            i = np.flatnonzero(m & (np.arange(len(C)) > 200))
            if not len(i): continue
            r1, r2 = Rs["五分", s], Rs["伸ばす", s]; W = pd.Series(np.where(np.isfinite(r1), r1 > 0, np.nan)).groupby(h).transform("mean").values
            out.append(pd.DataFrame(dict(pair=p, tf=tf, name=nm, t=d.index[i], hit=np.where(np.isfinite(r1[i]), r1[i] > 0, np.nan), rnd=W[i], R=r1[i], R2=r2[i], need=.5 + cost[0] / (3 * A[i]))))
    return pd.concat(out)


if __name__ == "__main__":
    d = pd.concat([one(p, t) for t in TF for p in E.PAIRS]); d = d[np.isfinite(d.hit) & np.isfinite(d.R2)]; d.to_pickle("/tmp/sakata.pkl"); pd.set_option("display.width", 230); rows = []
    for (n, tf), x in d.groupby(["name", "tf"], sort=False):
        if len(x) < 30: rows.append(dict(name=n, tf=tf, n=len(x))); continue
        x = x.reset_index(drop=True); v = x.hit - x.rnd; y = x.t.dt.year; rows.append(dict(name=n, tf=tf, n=len(x), hit=x.hit.mean() * 100, rnd=x.rnd.mean() * 100, need=x.need.mean() * 100, z=Z(v, x.t.dt.floor("D")), R=x.R.mean(), R2=x.R2.mean(), z2=Z(x.R2, x.t.dt.floor("D")), **{f"p{i + 1}": v[(y >= a) & (y < b)].mean() * 100 for i, (a, b) in enumerate(((0, 2011), (2011, 2017), (2017, 2024)))}, **{k: v[x.pair == k].mean() * 100 for k in E.PAIRS}))
    q = pd.DataFrame(rows); q["tf"] = pd.Categorical(q.tf, TF, ordered=True)
    for c, k in (("hit", 1), ("z", 1), ("R2", 3), ("n", 0)): print(f"\n### {dict(hit='的中率', z='適当との差の z', R2='伸ばした時の1回 (費用込みR)', n='回数')[c]}\n" + q.pivot(index="name", columns="tf", values=c).round(k).to_string())
    N = len(q.dropna(subset=["hit"])) * 2; g = np.random.default_rng(0); print("\n数", N, "偶然の線", round(float(np.quantile([g.normal(size=N).max() for _ in range(4000)], .95)), 2))
    print("\n上位 (的中)\n" + q.sort_values("z", ascending=False).head(10).round(2).to_string()); print("\n上位 (伸ばす)\n" + q.sort_values("z2", ascending=False).head(6).round(2).to_string()); print("\n下位\n" + q.sort_values("z").head(6).round(2).to_string())
    f = d.assign(法=d.name.str[:2]).groupby(["法", "tf"]).agg(n=("hit", "size"), hit=("hit", "mean"), rnd=("rnd", "mean"), need=("need", "mean"), R=("R", "mean")); print("\n法ごと\n" + f.round(3).to_string())
