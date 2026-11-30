"""作戦の動物園のまとめ: 全シャードの結果 → 年ごとに届いた作戦・他の年での成績・組み合わせ・未来を見ない選び方・手数料0.8pipsでの確認。
出力: reports/million_zoo.md と reports/million_zoo_top.csv"""
import os, sys, glob, pickle, itertools, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from fxpred import zoo
t0 = time.time()
R = pd.concat([pd.read_pickle(f) for f in glob.glob("out/zoo_*.pkl")], ignore_index=True)
T = {}
for f in glob.glob("out/trades_*.pkl"):
    T.update(pickle.load(open(f, "rb")))
Y = zoo.YEARS
def summ(df):
    M = df[Y].values
    df["届いた年"] = (M >= 100).sum(1); df["中央値"] = np.median(M, 1); df["元本割れ"] = (M < 5).sum(1); df["ほぼ全損"] = (M <= 1).sum(1)
    df["幾何平均"] = np.exp(np.log(np.maximum(M, 0.05) / 5).mean(1)) * 5
    return df
R = summ(R)
odd = int((R[Y].values > 1e4).sum())     # 1年で1億円を超えるのは計算の誤り (2026-11-30 の NaN の誤りの再発の見張り)
if odd:
    print(f"⚠️ 計算の誤りの疑い: 1億円を超える年が {odd} 件。結果を信用しないこと", flush=True)
print("単独の設定", len(R), "作戦", R.name.nunique(), flush=True)
# ---- 組み合わせ: 見込みのある作戦 (取引の表を残したもの) の上位どうし、違う家族
best = R[R.name.isin(T)].sort_values(["届いた年", "幾何平均"], ascending=False).drop_duplicates("name").head(160)
cand = list(best.name); fam = dict(zip(R.name, R.fam))
rows = []
for a, b in itertools.combinations(cand, 2):
    if fam[a] == fam[b]:
        continue
    for la, lb in ((25, 25), (13, 12)):
        rows.append({"name": f"{a} ×{la} + {b} ×{lb}", "fam": f"{fam[a]}+{fam[b]}", "lev": la + lb, "pair": True,
                     **zoo.year_sim([(T[a], la), (T[b], lb)])})
P = summ(pd.DataFrame(rows)) if rows else pd.DataFrame()
print("組み合わせ", len(P), f"{time.time() - t0:.0f}秒", flush=True)
A = pd.concat([R.assign(pair=False), P], ignore_index=True)
A["cfg"] = np.where(A.pair, A.name, A.name + " ×" + A.lev.astype(str))
# ---- 年ごとに届いた設定と、代表 (届いたものの中で他の年の幾何平均が最も高い) の他の年
L = ["# 作戦の動物園: 5万→1年で100万 (GitHub Actions で総当たり)", "",
     f"作戦 {R.name.nunique()} 種 (家族 {R.fam.nunique()} × 時間足4 × 絞り込み4 × 決済5 × 重ね持ち) × 倍率5段階 = 単独 {len(R)} 通り、"
     f"組み合わせ {len(P)} 通り。年ごと (1〜12月) に 5万から、合計25倍まで、100万に届いたら止める。",
     "手数料: 往復0.2pips × 時間帯の倍率 (costs.DEFAULT) + 滑り0.1pips。日本時間5〜7時には入らない。取引は年末に手じまい。"
     "1分足の欠けた平日をまたぐ取引は除く。決済は足の終わりで計上し、同時刻の入りは悪い方の順で (組織4の指摘を反映)。",
     (f"⚠️ 計算の誤りの疑い: 1年で1億円を超える結果が {odd} 件ある。この報告は信用しないこと" if odd else "点検: 1年で1億円を超える異常な結果はなし"), "",
     "## 年ごとに100万に届いた設定", "", "| 年 | 届いた設定の数 | 最高 (万円) | 代表の設定 | 代表の他の年: 届いた年 / 中央値 / 元本割れ |", "|---|---|---|---|---|"]
reps = []
for y in Y:
    w = A[A[y] >= 100]
    if w.empty:
        b = A.sort_values(y, ascending=False).iloc[0]
        L.append(f"| {y} | 0 | {b[y]:.0f} | (最高) {b.cfg} | |"); continue
    oth = [z for z in Y if z != y]
    g = np.exp(np.log(np.maximum(w[oth].values, 0.05) / 5).mean(1))
    b = w.iloc[int(np.argmax(g))]; reps.append(b.name)
    ov = b[oth].values.astype(float)
    L.append(f"| {y} | {len(w)} | {w[y].max():.0f} | {b.cfg} | {(ov >= 100).sum()}年 / {np.median(ov):.1f}万 / {(ov < 5).sum()}年 |")
L += ["", "## 代表の設定を全部の年で (万円)", "", "| 設定 | " + " | ".join(str(y) for y in Y) + " |", "|---|" + "---|" * len(Y)]
for k in dict.fromkeys(reps):
    b = A.loc[k]; L.append(f"| {b.cfg} | " + " | ".join(f"{b[y]:.0f}" for y in Y) + " |")
L += ["", "## 全期間で届いた年が多い設定 (上位15)", "", "| 設定 | 届いた年 | 中央値 | 幾何平均 | 元本割れ | ほぼ全損 |", "|---|---|---|---|---|---|"]
for _, b in A.sort_values(["届いた年", "幾何平均"], ascending=False).head(15).iterrows():
    L.append(f"| {b.cfg} | {b['届いた年']} | {b['中央値']:.1f} | {b['幾何平均']:.1f} | {b['元本割れ']} | {b['ほぼ全損']} |")
# ---- 未来を見ない選び方 (前の年までの幾何平均・届いた年の数で選ぶ)
L += ["", "## 未来を見ない選び方: その年より前の年だけで選び、その年に使う", "", "| 年 | 選び方A: 前の年までの幾何平均が最大 | 資金 | 選び方B: 前の年までに届いた年が最多 | 資金 |", "|---|---|---|---|---|"]
wf = {"A": [], "B": []}
for y in Y[3:]:
    past = [z for z in Y if z < y]
    M = A[past].values
    ga = np.exp(np.log(np.maximum(M, 0.05) / 5).mean(1)); hb = (M >= 100).sum(1) + ga / 1e3
    a, b = A.iloc[int(np.argmax(ga))], A.iloc[int(np.argmax(hb))]
    wf["A"].append(a[y]); wf["B"].append(b[y])
    L.append(f"| {y} | {a.cfg} | {a[y]:.1f}万 | {b.cfg} | {b[y]:.1f}万 |")
for k, v in wf.items():
    v = np.array(v); L.append(f"\n選び方{k}: 届いた年 {(v >= 100).sum()} / {len(v)}、中央値 {np.median(v):.1f}万、元本割れ {(v < 5).sum()}年、ほぼ全損 {(v <= 1).sum()}年")
# ---- 手数料 一律0.8pips で上位を確かめ直す
top = A[~A.pair].sort_values(["届いた年", "幾何平均"], ascending=False).drop_duplicates("name").head(20)
if len(top):
    from fxpred import m1data
    m1 = m1data.load(); miss = zoo.missing_days(); bars = {}
    L += ["", "## 手数料を一律0.8pipsにした時 (単独の上位20)", "", "| 設定 | 届いた年 (今の手数料) | 届いた年 (0.8pips) | 中央値 (0.8pips) |", "|---|---|---|---|"]
    for _, b in top.iterrows():
        bars.setdefault(b.tf, zoo.bars(m1, b.tf)); d = bars[b.tf]
        sig = dict(zoo.families(d, b.tf))[b.fam]; ex = dict(zoo.EXITS[b.exit])
        if ex.get("hold") == 0:
            ex["hold"] = zoo.HOLD[b.tf]
        t = zoo.trades(d, zoo._filt(d, sig, b.filt), ex, stack=bool(b.stack), flat_cost=0.008, miss=miss)
        v = np.array(list(zoo.year_sim([(t, b.lev)]).values()))
        L.append(f"| {b.cfg} | {b['届いた年']} | {(v >= 100).sum()} | {np.median(v):.1f} |")
os.makedirs("reports", exist_ok=True)
open("reports/million_zoo.md", "w").write("\n".join(L) + "\n")
A.sort_values(["届いた年", "幾何平均"], ascending=False).head(300).drop(columns=["name"], errors="ignore").to_csv("reports/million_zoo_top.csv", index=False)
print("まとめ完了", f"{time.time() - t0:.0f}秒")
