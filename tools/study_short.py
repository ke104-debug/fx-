"""短い取引 (長くて4時間) を、運を切り離して探す (2026-12-30 利用者『運を切り離して、割と短いスパンで取引して利益を出せるように』)。
合格の線は結果を見る前に固定: 毎年、過去だけで選んで翌年に使い、(1) 3つの期間すべてプラス (2) 上位5%の勝ちを除いてもプラス (3) 勝った年が7割以上。
日本時間 8:00〜24:00 だけ (早朝は売値だけの足で幻が出る)。費用 往復 8時台 1.2pips・ほか 0.7pips (買値・売値の実データに合わせた)。data/m1 と jpholiday が要る"""
import sys; sys.path.insert(0, "."); sys.path.insert(0, "tools")
import io, contextlib, numpy as np, pandas as pd
with contextlib.redirect_stdout(io.StringIO()): import study_flows2 as f
D, G = f.D, f.G; HH = [(h, m) for h in range(8, 24) for m in (0, 15, 30, 45)] + [(9, 55)]; HH = sorted(HH)
P = {hm: f.P(*hm).values for hm in HH}; mins = {hm: hm[0] * 60 + hm[1] for hm in HH}; yr = D.year.values
cost = lambda hm: 1.2 if hm[0] == 8 else .7
biz = f.biz.values.astype(bool); last5 = np.zeros(len(D), bool); first3 = np.zeros(len(D), bool)
for _, g in pd.Series(f.BD, index=f.BD).groupby([f.BD.year, f.BD.month]): last5 |= D.isin(g.index[-3:]); first3 |= D.isin(g.index[:3])
DAY = {"毎日": biz, "五十日": G.values.astype(bool), "月末3日": last5, "月初3日": first3, **{f"{'月火水木金'[k]}": biz & (D.dayofweek == k) for k in range(5)}}
rows, M = [], []
def add(fam, name, r, c): rows.append((fam, name)); M.append(np.where(np.isfinite(r), r - c, np.nan).astype(np.float32))
for a in HH:                                   # A 時刻だけ
    for L in (30, 60, 120, 180, 240):
        b = next((x for x in HH if mins[x] == mins[a] + L), None)
        if b is None: continue
        mv = (P[b] - P[a]) * 100
        for nm, k in DAY.items():
            for s in (1, -1): add("時刻", f"{a[0]}:{a[1]:02d}+{L}分 {nm} {'買い' if s == 1 else '売り'}", np.where(k, s * mv, np.nan), cost(a))
sd = lambda v: pd.Series(v).rolling(60, min_periods=30).std().shift().values
for a in HH:                                   # B 直前の動きに乗る/逆らう
    for back in (30, 60, 120, 240):
        z = next((x for x in HH if mins[x] == mins[a] - back), None)
        if z is None: continue
        pre = (P[a] - P[z]) * 100; q = pre / sd(pre)
        for L in (30, 60, 120, 240):
            b = next((x for x in HH if mins[x] == mins[a] + L), None)
            if b is None: continue
            mv = (P[b] - P[a]) * 100
            for th in (1., 2.):
                k = biz & (np.abs(q) >= th)
                for s, w in ((1, "乗る"), (-1, "逆らう")): add("直前の動き", f"{a[0]}:{a[1]:02d} 直前{back}分が{th:g}σ以上 {w} +{L}分", np.where(k, s * np.sign(pre) * mv, np.nan), cost(a))
M = np.array(M); fam = np.array([r[0] for r in rows]); print(len(M), "通り", flush=True)
def stat(x):
    x = x[np.isfinite(x)]; return (x.mean(), x.mean() / x.std() * len(x) ** .5, len(x)) if len(x) > 5 else (0, 0, len(x))
def wf(sel, k, tmin):
    out = []
    for y in range(2010, 2027):
        a = M[sel][:, yr < y]; n = np.isfinite(a).sum(1); mu = np.nanmean(a, 1); h = yr[yr < y] >= y - 5; m5 = np.nanmean(a[:, h], 1)
        t = np.where((n >= 150) & (m5 > 0), mu / (np.nanstd(a, 1) / np.sqrt(np.maximum(n, 1))), -9); pk = np.argsort(-t)[:k]; pk = pk[t[pk] >= tmin]
        b = M[sel][pk][:, yr == y] if len(pk) else np.zeros((0, (yr == y).sum()))
        out.append(np.nansum(b, 0) / k if len(pk) else np.zeros((yr == y).sum()))
    s = pd.Series(np.concatenate(out), index=D[yr >= 2010]); return s
def show(nm, s):
    v = s[s != 0]; y = s.index.year; t = lambda q: q.mean() / q.std() * len(q) ** .5 if q.std() > 0 else 0; g = v.groupby(v.index.year).sum(); cut = v.sort_values()[:int(len(v) * .95)]
    ok = all(s[m].sum() > 0 for m in (y < 2016, (y >= 2016) & (y < 2022), y >= 2022)) and cut.sum() > 0 and (g > 0).mean() >= .7
    print(f"{'○' if ok else '×'} {nm:30s} 1年{len(v) / 16.9:4.0f}日 1日{v.mean():+.2f}pips t{t(v):.2f} [{s[y < 2016].sum():+.0f} {s[(y >= 2016) & (y < 2022)].sum():+.0f} {s[y >= 2022].sum():+.0f}] 勝率{(v > 0).mean():.0%} 上位5%を除く{cut.sum():+.0f} 勝った年{(g > 0).sum()}/{len(g)}", flush=True); return ok
if __name__ == "__main__":
    np.seterr(all="ignore"); import warnings; warnings.filterwarnings("ignore")
    for nm, sel in (("時刻", fam == "時刻"), ("直前の動き", fam == "直前の動き")):
        for k in (5, 20):
            for tm in (2.5, 3.5): show(f"{nm} 上位{k} t>{tm}", wf(sel, k, tm))
    ng = np.array([(r[0] == "時刻") and "五十日" not in r[1] for r in rows]); show("時刻 (五十日を除く) 上位20 t>3", wf(ng, 20, 3.))
    a = f.G.values.astype(bool); fx = np.where(a, np.nan_to_num((P[(9, 55)] - P[(8, 0)]) * 100 - 1.2), 0) + np.where(a, np.nan_to_num((P[(9, 55)] - P[(12, 0)]) * 100 - .7), 0) if (12, 0) in P else 0
    show("今の五十日 (買い+売り)", pd.Series(fx, index=D)["2010":])
    print("--- 2026年までの全部で強い順 (参考。選んだ後の数字なので良く見える)")
    r = [(stat(M[i]), i) for i in range(len(M))]; r = sorted([x for x in r if x[0][2] >= 200], key=lambda x: -x[0][1])[:25]
    for (m, t, n), i in r: x = M[i]; q = lambda w: np.nanmean(x[w]); c = np.sort(x[np.isfinite(x)])[:int(n * .95)]; print(f"  t{t:.1f} {m:+.2f}pips {n}回 {rows[i][1]} [{q(yr < 2012):+.1f} {q((yr >= 2012) & (yr < 2020)):+.1f} {q(yr >= 2020):+.1f}] 上位5%除く平均{c.mean():+.2f}")
