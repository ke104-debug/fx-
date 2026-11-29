import sys, numpy as np, pandas as pd
R = pd.read_pickle("results.pkl"); Y = [c for c in R.columns if isinstance(c, (int, np.integer))]
M = R[Y].values
R["届いた年"] = (M >= 100).sum(1); R["中央値"] = np.median(M, 1); R["全損に近い年"] = (M <= 1).sum(1); R["元本割れの年"] = (M < 5).sum(1)
R["幾何平均"] = np.exp(np.log(np.maximum(M, 0.05) / 5).mean(1)) * 5
print("試した設定:", len(R))
print("\n## 年ごと: 100万に届いた設定の数と、代表 (届いたものの中で他の年の中央値が最も高い)")
rep = {}
for y in Y:
    w = R[R[y] >= 100]
    if len(w) == 0:
        b = R.sort_values(y, ascending=False).iloc[0]
        print(f"{y}: 届いた設定 0 / 最高 {b[y]:.0f}万 ({b.cfg})"); continue
    b = w.sort_values("中央値", ascending=False).iloc[0]; mx = w.sort_values(y, ascending=False).iloc[0]
    rep[y] = b.name
    oth = [b[z] for z in Y if z != y]
    print(f"{y}: 届いた設定 {len(w)} / 最高 {mx[y]:.0f}万 / 代表: {b.cfg} → {y}年 {b[y]:.0f}万。他の年: 届いた {sum(v >= 100 for v in oth)}年・中央値 {np.median(oth):.1f}万・元本割れ {sum(v < 5 for v in oth)}年・ほぼ全損 {sum(v <= 1 for v in oth)}年")
print("\n## 代表の設定を全部の年で (万円)")
tab = R.loc[list(dict.fromkeys(rep.values()))].set_index("cfg")[Y].round(0).astype(int)
print(tab.to_string())
print("\n## 全期間で最も安定した設定 (届いた年が多い順・同じなら中央値)")
print(R.sort_values(["届いた年", "中央値"], ascending=False).head(10)[["cfg", "届いた年", "中央値", "幾何平均", "元本割れの年", "全損に近い年"]].round(1).to_string())
print("\n## 未来を見ない選び方: その年より前の年だけで最も良かった設定 (前の年までの幾何平均が最大) を、その年に使う")
for y in Y[3:]:
    past = [z for z in Y if z < y]
    g = np.exp(np.log(np.maximum(R[past].values, 0.05) / 5).mean(1))
    b = R.iloc[int(np.argmax(g))]
    print(f"{y}: {b.cfg} → {b[y]:.1f}万 (前の年までの幾何平均 {g.max()*5:.1f}万)")
