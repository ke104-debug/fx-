"""100万の課題 第2弾: 前の期間の成績だけで作戦を選び直しながら、資金に合わせて倍率を変える (全部、未来を見ない)。
- 候補は全部の作戦 (第1弾のように『23年で良かったもの』に絞らない)
- 四半期ごと (または1年ごと) に、その前の W 期間の成績が良い上位 K 本を選び、次の期間だけ使う
- 倍率: 最初は L_lo。資金が thr 倍になったら L_hi (25倍) に上げ、最高値から dd 以上減ったら L_lo に戻す (勝っている時だけ攻める)
- 年の初めに5万円、100万で止める。合計25倍まで。年末に手じまい済み (zoo.trades)
- 方法の設定そのものも、その年より前の年の成績だけで選ぶ (二重のウォークフォワード)
出力: reports/million_zoo2.md"""
import os, sys, glob, pickle, itertools, time
import numpy as np, pandas as pd
from numba import njit
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
t0 = time.time()
T = {}
for f in glob.glob("out/trades_*.pkl"):
    T.update(pickle.load(open(f, "rb")))
names = sorted(T); print("作戦", len(names), flush=True)
# ---- 作戦ごとの四半期の成績 (倍率10で1本だけ持った時の対数の増え方。選ぶ材料にだけ使う)
Q = pd.period_range("2004Q1", "2026Q4", freq="Q"); qi = {q: k for k, q in enumerate(Q)}
G = np.zeros((len(names), len(Q)), np.float32)
for s, n in enumerate(names):
    t = T[n]
    q = t.entry.dt.tz_localize(None).dt.to_period("Q").map(qi).values
    g = np.log(np.maximum(1 + 10 * t.rk.values * t.R.values, 0.01))
    np.add.at(G[s], q, g)
print("四半期の成績", f"{time.time() - t0:.0f}秒", flush=True)
ALL = pd.concat([t.assign(s=k) for k, (n, t) in enumerate((n, T[n]) for n in names)], ignore_index=True).sort_values(["entry", "s"], kind="stable")
EN, XN, RR, RK, SS = (ALL.entry.values.astype("int64"), ALL.exit.values.astype("int64"), ALL.R.values.astype(np.float64),
                      ALL.rk.values.astype(np.float64), ALL.s.values)
QOF = pd.DatetimeIndex(ALL.entry).tz_localize(None).to_period("Q").map(qi).values
BYQ = {q: np.where(QOF == q)[0] for q in range(len(Q))}          # 四半期ごとの取引の位置 (速くするため)
@njit(cache=True)
def run_period(en, xn, R, rk, eq, peak, init, goal, cap, lo, hi, thr, ddl, K):
    k = len(en); ox = np.empty(k, np.int64); op = np.empty(k); ol = np.empty(k); no = 0
    for t in range(k):
        w = 0
        for q in range(no):
            if ox[q] <= en[t]:
                eq += op[q]
            else:
                ox[w] = ox[q]; op[w] = op[q]; ol[w] = ol[q]; w += 1
        no = w; peak = max(peak, eq)
        if eq <= init * 0.02 or eq >= goal:
            break
        L = hi if (eq >= thr * init and 1 - eq / peak < ddl) else lo
        used = 0.0
        for q in range(no):
            used += ol[q]
        Lt = min(L / K, cap - used)
        if Lt < 0.5:
            continue
        ox[no] = xn[t]; op[no] = max(eq * Lt * rk[t] * R[t], -eq); ol[no] = Lt; no += 1
    for q in range(no):
        eq += op[q]
    return eq, max(peak, eq)
def year(y, W, K, lo, hi, thr, ddl, per):
    eq = peak = 5.0
    qs = [qi[pd.Period(f"{y}Q{j}", freq="Q")] for j in range(1, 5)]
    blocks = [qs] if per == "年" else [[q] for q in qs]
    for b in blocks:
        start = b[0]; past = slice(max(0, start - W), start) if W else slice(0, start)
        score = G[:, past].sum(1)
        pick = np.argsort(-score)[:K]
        ix = np.concatenate([BYQ[q] for q in b]); ix = np.sort(ix)
        m = ix[np.isin(SS[ix], pick)]
        if len(m):
            eq, peak = run_period(EN[m], XN[m], RR[m], RK[m], eq, peak, 5.0, 100.0, 25.0, lo, hi, thr, ddl, K)
        if eq >= 100 or eq <= 0.1:
            break
    return eq
YEARS = list(range(2007, 2027))
cfgs = list(itertools.product(("四半期", "年"), (4, 8, 12, 0), (1, 3, 5, 10), (5, 10, 25), (25,), (1.0, 1.5, 2.5, 99.0), (0.3, 0.5, 1.0)))

cfgs = [c for c in cfgs if not (c[3] == 25 and c[5] != 1.0)]          # 最初から25倍なら上げる決まりは要らない
rows = []
for per, W, K, lo, hi, thr, ddl in cfgs:
    Wq = W if per == "四半期" else W
    r = {y: year(y, Wq, K, lo, hi, thr, ddl, per) for y in YEARS}
    rows.append({"選び直し": per, "振り返り": f"{W}期" if W else "全部", "本数": K, "最初の倍率": lo, "上げる資金": thr, "戻す下落": ddl, **r})
R = pd.DataFrame(rows); M = R[YEARS].values
R["届いた年"] = (M >= 100).sum(1); R["中央値"] = np.median(M, 1); R["元本割れ"] = (M < 5).sum(1); R["ほぼ全損"] = (M <= 1).sum(1)
R["幾何平均"] = np.exp(np.log(np.maximum(M, 0.05) / 5).mean(1)) * 5
print("方法の設定", len(R), f"{time.time() - t0:.0f}秒", flush=True)
desc = lambda b: f"{b['選び直し']}ごと・振り返り{b['振り返り']}・上位{b['本数']}本・最初{b['最初の倍率']}倍" + ("" if b["上げる資金"] in (1.0, 99.0) and b["最初の倍率"] == 25 else f"・{b['上げる資金']}倍になったら25倍 (下落{int(b['戻す下落']*100)}%で戻す)" if b["上げる資金"] < 99 else "・倍率固定")
L = ["# 100万の課題 第2弾: 前の成績だけで選び直し、勝っている時だけ攻める (GitHub Actions)", "",
     f"候補は全部の作戦 {len(names)} 種 (第1弾の『23年で良かったもの』への絞り込みをやめた)。選ぶ材料はいつもその期間より前の成績だけ。"
     f"方法の設定 {len(R)} 通り × 2007〜2026年。手数料・年末の手じまい・欠けた日・ロールオーバーの扱いは第1弾 (reports/million_zoo.md) と同じ。", "",
     "## 方法の設定ごとの成績 (届いた年が多い順、上位20)", "", "| 方法 | 届いた年 /20 | 中央値 | 幾何平均 | 元本割れ | ほぼ全損 | 届いた年 |", "|---|---|---|---|---|---|---|"]
for _, b in R.sort_values(["届いた年", "幾何平均"], ascending=False).head(20).iterrows():
    L.append(f"| {desc(b)} | {b['届いた年']} | {b['中央値']:.1f} | {b['幾何平均']:.1f} | {b['元本割れ']} | {b['ほぼ全損']} | {', '.join(str(y) for y in YEARS if b[y] >= 100)} |")
L += ["", "※この表は方法の設定を20年全体の結果で選んでいる (設定選びは後知恵)。下の二重のウォークフォワードが正直な成績", "",
      "## 二重のウォークフォワード: 方法の設定も、その年より前の年の成績だけで選ぶ", "", "| 年 | 選んだ方法 (前の年までの幾何平均が最大) | 資金 |", "|---|---|---|"]
wf = []
for y in YEARS[2:]:
    past = [z for z in YEARS if z < y]
    g = np.exp(np.log(np.maximum(R[past].values, 0.05) / 5).mean(1))
    b = R.iloc[int(np.argmax(g))]; wf.append(b[y])
    L.append(f"| {y} | {desc(b)} | {b[y]:.1f}万 |")
wf = np.array(wf)
L.append(f"\n二重のウォークフォワード: 届いた年 {(wf >= 100).sum()} / {len(wf)}、中央値 {np.median(wf):.1f}万、元本割れ {(wf < 5).sum()}年、ほぼ全損 {(wf <= 1).sum()}年、最高 {wf.max():.1f}万")
os.makedirs("reports", exist_ok=True)
open("reports/million_zoo2.md", "w").write("\n".join(L) + "\n")
R.sort_values(["届いた年", "幾何平均"], ascending=False).to_csv("reports/million_zoo2_all.csv", index=False)
print("完了", f"{time.time() - t0:.0f}秒")
