import sys, pickle; sys.path[:0] = [".", "tools"]
import numpy as np, pandas as pd, study_combos as K
F, E = K.F, K.E; TFS = ["5min", "15min", "30min", "1h", "4h"]; pd.set_option("display.width", 250)
def get(s):
    a = [pickle.load(open(f"{K.DIR}/{t}_{s}.pkl", "rb")) for t in TFS]; return sum(c for c, _ in a), pd.concat([r for _, r in a if len(r)], ignore_index=True)
def cand(r): return r[(r.m >= 3) & (r.EURJPY > 0) & (r.EURUSD > 0) & (r.t_eur >= 2)] if "t_eur" in r else r.iloc[:0]
def nm(v):
    L = lambda n: n if n == "-" else {"両方": n + "/" + K.SELL[n], "買い": n if v.way > 0 else K.SELL[n], "売り": K.SELL[n] if v.way > 0 else n}[v.sides]
    return f"{v.tf} | {L(v.x)} + {L(v.y)} | {'付く' if v.way > 0 else '逆らう'} {v.sides} | {K.TM[int(v.t_)]} | {['', '流れに順', '流れに逆'][int(v.a) + 1]} | {K.EX[int(v.e)][:8]}"
if __name__ == "__main__":
    n, r = get(0); fk = [get(s)[1] for s in range(1, 11)]; print("部品", len(K.SELL), "・組み合わせ", len(K.SELL) * (len(K.SELL) - 1) // 2, "・回数の条件を満たした数", n)
    print("偽の相場の一番良い値", sorted(round(f.m.max(), 2) for f in fk)); c = cand(r); cf = [len(cand(f)) for f in fk]
    for t in (2.5, 3, 3.5, 4, 4.5): print(f"  {t}以上: 本物 {(r.m >= t).sum()}・偽の平均 {np.mean([(f.m >= t).sum() for f in fk]):.1f}・最大 {max((f.m >= t).sum() for f in fk)}")
    g = r[r.m >= 3]; print("3以上のうち、ユーロ2つとも費用込みプラス: 本物", f"{((g.EURJPY > 0) & (g.EURUSD > 0)).sum()}/{len(g)}", " 候補: 本物", len(c), "偽", cf)
    g2 = pd.concat([f[f.m >= 3] for f in fk]); print("  偽では", f"{((g2.EURJPY > 0) & (g2.EURUSD > 0)).sum()}/{len(g2)}")
    f_ = lambda v: f"- {v.m:.2f} {nm(v)}: {int(v.n)}回 {v.R:+.3f}R 勝{v.win:.0%} ({v.p1:+.2f}/{v.p2:+.2f}/{v.p3:+.2f}) 年{v.yr:.0%} | ユーロ円 {v.EURJPY:+.3f} ユーロドル {v.EURUSD:+.3f} t{v.t_eur:.1f}"
    print("\n### ドル円の上位40"); [print(f_(v)) for v in r.sort_values("m", ascending=False).head(40).itertuples()]
    print("\n### 候補 (ユーロの t の順)"); [print(f_(v)) for v in c.sort_values("t_eur", ascending=False).head(45).itertuples()]
    print("\n時間帯", r[r.m >= 3].t_.map(lambda i: K.TM[int(i)]).value_counts().to_dict(), "候補", c.t_.map(lambda i: K.TM[int(i)]).value_counts().to_dict(), "足", c.tf.value_counts().to_dict())
    # 部品1つずつの的中率 (五分: 損切り・利確とも 1.5A、3通貨まとめて)
    rows = []
    for tf in TFS:
        for p in E.PAIRS:
            q = F.prepare(F.base(p), tf, pip=E.PAIRS[p][2])
            for x in K.SELL:
                for k in (0, 1):
                    i = np.flatnonzero(q["F"][k][x] & q["warm"]); v = q["R"][0, k, i]; h = q["d"].index[i].hour; w = np.isfinite(v); W = pd.Series(q["R"][0, k] > 0).groupby(q["d"].index.hour).mean(); rows.append((tf, x if k == 0 else K.SELL[x], w.sum(), (v[w] > 0).sum(), W.reindex(h[w]).sum(), v[w].sum()))
    d = pd.DataFrame(rows, columns=["tf", "x", "n", "hit", "rnd", "R"]).groupby(["x", "tf"], sort=False).sum(); d["的中"], d["適当"], d["平均R"] = d.hit / d.n * 100, d.rnd / d.n * 100, d.R / d.n; d["差"] = d["的中"] - d["適当"]
    d.to_pickle("/tmp/single.pkl")
    for c_ in ("的中", "差", "平均R", "n"): print(f"\n### 部品1つの{c_}\n", d[c_].unstack()[TFS].round(3 if c_ == "平均R" else 1).to_string())
