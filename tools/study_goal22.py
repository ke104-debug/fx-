"""月22% に届くか (結果 reports/goal22.md)。A部・B部・F部を同時に、張りの倍率を変えて複利で回す。個人の上限 25倍を守る。python tools/study_goal22.py"""
import sys; sys.path.insert(0, "."); sys.path.insert(0, "tools")
import io, contextlib, numpy as np, pandas as pd
with contextlib.redirect_stdout(io.StringIO()): import study_flows2 as f
from fxpred import evolve as ev, m1data
raw = m1data.resample(f.M["USDJPY"], "15min"); d = ev.prepare(raw); C = d.Close.values
rows = []
for k, g in ev.BENCH.items():      # 損切り幅 = 1ATR (最低5pips)
    t = ev.trades(d, g, {}); i = d.index.get_indexer(t.time_utc); a = np.maximum(d.atr.values[i], .05)
    rows.append(pd.DataFrame({"day": t.exit_utc.dt.tz_localize(None).dt.floor("D"), "R": t.R.values, "stop": a / C[i], "w": 1.5, "k": k}))
px = f.P(9, 55)
for k, x in (("F買い", f.R(f.G, 1, (8, 0), (9, 55))), ("F売り", f.R(f.G, -1, (9, 55), (12, 0)))):
    rows.append(pd.DataFrame({"day": x.index, "R": x.values, "stop": .15 / px.reindex(x.index).ffill().values, "w": 1., "k": k}))
T = pd.concat(rows); T = T[T.day >= "2004-03-01"].dropna(); days = pd.date_range("2004-03-01", "2026-11-24", freq="B")
S = T.assign(x=T.R * T.w * .00243).groupby("day").x.sum().reindex(days).fillna(0)
def run(m, cut=1., legs=None, cap=25., seed=None):
    q = T if legs is None else T[T.k.isin(legs)]
    risk = np.minimum(m * .00243 * q.w, cap / (1 if legs else 2) * q.stop)       # 1回の損 (資金比)。A・B と F が重なる時のため上限を半分ずつ
    r = q.R - (1 - cut) * q.groupby("k").R.transform("mean")
    return (r * risk).groupby(q.day).sum().reindex(days).fillna(0)
def rep(n, s):
    e = np.log1p(s.clip(lower=-.99)).cumsum(); mo = np.expm1(np.log1p(s.clip(lower=-.99)).resample("MS").sum()); dd = 1 - np.exp((e - e.cummax()).min()); y = len(days) / 261
    print(f"{n:34s} 年{np.expm1(e.iloc[-1] / y):+7.1%} 月{np.expm1(e.iloc[-1] / y / 12):+6.1%} 最大下落{dd:5.0%} 月22%以上だった月 {(mo >= .22).mean():4.0%} 赤字の月 {(mo < 0).mean():4.0%} 最悪の月 {mo.min():+.0%}")
if __name__ == "__main__":
    sh = lambda s: s.mean() / s.std() * 261 ** .5
    print("年のシャープ比: 全部", round(sh(S), 2), {k: round(sh(run(1, legs=[k])), 2) for k in T.k.unique()}, "2022年から", round(sh(S["2022":]), 2)); need = 12 * np.log(1.22)
    print(f"月22% = 年{1.22**12 - 1:.0%}。張りを最適にしても必要なシャープ比 {np.sqrt(2 * need):.2f} (半分の張りなら {np.sqrt(need / .375):.2f})")
    for c, nm in ((1., "計算どおり"), (.6, "力が6割に落ちた時")):
        print("--", nm)
        for m in (1, 2, 4, 8, 15, 30, 1000): rep(f"張り {m}倍" if m < 1000 else "いつも25倍の上限まで", run(m, c))
    print("-- 24時間のどこで勝っているか: 時刻ごとの癖を過去だけで見つけて翌年に使う (30分ごと・3通貨・売り買い・週の曜日/五十日)")
    HH = [(h, m) for h in range(24) for m in (0, 30)]; F2 = {"毎日": f.biz, "五十日": f.G, **{f"{'月火水木金'[w]}曜": pd.Series(f.D.dayofweek == w, index=f.D) for w in range(5)}}
    X = {}
    for p, cost in (("USDJPY", .4), ("EURJPY", .8), ("EURUSD", .5)):
        P = {i: f.at(p, "Asia/Tokyo", hm) for i, hm in enumerate(HH)}
        for i in range(48):
            for L in (1, 2, 4):
                if i + L >= 48: continue
                mv = (P[i + L] - P[i]) / f.s.PIP[p]
                for nm, k in F2.items(): X[(p, i, L, nm)] = (mv.where(k.values.astype(bool)), cost)
    M = np.array([v[0].values for v in X.values()]); K = np.array([v[1] for v in X.values()]); yr = f.D.year.values; print(len(X) * 2, "通り")
    for th in (2.5, 3., 3.5, 4.5):
        tot = []
        for y in range(2010, 2027):
            a = M[:, yr < y]; n = np.isfinite(a).sum(1); mu = np.nanmean(a, 1); t = (np.abs(mu) - K) / (np.nanstd(a, 1) / np.sqrt(n)); pk = np.flatnonzero((t > th) & (n > 200))
            b = M[pk][:, yr == y]; tot.append((len(pk), np.nansum(np.sign(mu[pk])[:, None] * b - K[pk][:, None] * np.isfinite(b)), np.isfinite(b).sum()))
        z = np.array(tot, float); print(f"過去の t>{th}: 毎年 {z[:, 0].mean():.0f}個・翌年の1回平均 {z[:, 1].sum() / max(z[:, 2].sum(), 1):+.2f}pips・プラスの年 {(z[:, 1] > 0).sum()}/17", {"10-15": round(z[:6, 1].sum() / max(z[:6, 2].sum(), 1), 2), "16-21": round(z[6:12, 1].sum() / max(z[6:12, 2].sum(), 1), 2), "22-": round(z[12:, 1].sum() / max(z[12:, 2].sum(), 1), 2)})
    a = M[:, yr < 2024]; n = np.isfinite(a).sum(1); mu = np.nanmean(a, 1); t = (np.abs(mu) - K) / (np.nanstd(a, 1) / np.sqrt(n)); ks = list(X)
    print("2023年までで強い時刻 → 2024年から");
    for j in np.argsort(-np.where(n > 200, t, -9))[:12]: b = np.sign(mu[j]) * M[j][yr >= 2024] - K[j]; b = b[np.isfinite(b)]; p, i, L, nm = ks[j]; print(f"  {p} {HH[i][0]}:{HH[i][1]:02d} から{L*30}分 {nm} {'買い' if mu[j] > 0 else '売り'} t{t[j]:.1f} {abs(mu[j]) - K[j]:+.1f}pips → {b.mean():+.1f}pips (t{b.mean() / b.std() * len(b) ** .5:.1f})")
