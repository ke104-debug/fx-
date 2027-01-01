import numpy as np, pandas as pd
d = pd.read_pickle("/tmp/cp.pkl"); TF = ["1min", "5min", "15min", "30min", "1h", "4h", "1D"]
K = ["n", "hit", "rnd", "z", "need", "H", "n2", "hit2", "rnd2", "need2", "z2", "R2"]
def Z(v, day):
    """同じ日 (3通貨まとめて) の重なりを1つの塊として数えた z"""
    g = (v - v.mean()).groupby(day).sum(); return v.sum() / (g ** 2).sum() ** .5
def S(x): return s0(x).reindex(K)
def s0(x):
    a, b = x[(x.r1 >= 0) & x.b1.notna()], x[(x.r2 >= 0) & x.b2.notna()]; n = len(a)
    if n < 30: return pd.Series(dict(n=n))
    v = a.r1 - a.b1; u = b.r2 - b.b2
    return pd.Series(dict(n=n, hit=a.r1.mean() * 100, rnd=a.b1.mean() * 100, z=Z(v, a.day), need=50 + a.c1.mean() * 50, H=a.H.median(), n2=len(b), hit2=b.r2.mean() * 100, rnd2=b.b2.mean() * 100, need2=b.be2.mean() * 100, z2=Z(u, b.day), R2=b.R.mean()))
if __name__ == "__main__":
    pd.set_option("display.width", 220); f = lambda g: d.groupby(g, sort=False).apply(S, include_groups=False)
    print("## 時間足ごと (全部の形)\n", f(["tf"]).reindex(TF).round(2).to_string()); print("\n## 大きさ別\n", f(["tf", "w"]).round(2).to_string()); print("\n## 形ごと (全部の足)\n", f(["name"]).round(2).sort_values("hit").to_string())
    q = d.groupby(["name", "tf"], sort=False).apply(S, include_groups=False).reset_index(); q["tf"] = pd.Categorical(q.tf, TF, ordered=True); print("\n## 形×足 五分の的中率\n", q.pivot(index="name", columns="tf", values="hit").round(1).to_string()); print("\n## 適当との差の z\n", q.pivot(index="name", columns="tf", values="z").round(1).to_string()); print("\n## 回数\n", q.pivot(index="name", columns="tf", values="n").to_string()); print("\n## 教科書の1回平均R\n", q.pivot(index="name", columns="tf", values="R2").round(3).to_string())
    print("\n## z 上位\n", q.sort_values("z", ascending=False).head(12).round(2).to_string()); print("\n## z 下位\n", q.sort_values("z").head(8).round(2).to_string())
    for r in q[q.n >= 100].sort_values("z", ascending=False).head(8).to_dict("records"):
        x = d[(d["name"] == r["name"]) & (d.tf == r["tf"]) & (d.r1 >= 0)]; x = x.assign(v=(x.r1 - x.b1) * 100)
        print(r["name"], r["tf"], int(r["n"]), "適当との差(点) 通貨", x.groupby("pair").v.mean().round(1).to_dict(), "年代", x.groupby(pd.cut(x.y, [2003, 2010, 2016, 2023])).v.mean().round(1).tolist(), "大きさ", x.groupby("w").v.mean().round(1).to_dict())
