"""ユーロの研究で残った候補の徹底シミュレーション (2027-01-01)。python tools/study_eur_sim.py
入り方は確定した1時間足、値動きは15分足で追う (見張りを細かくした、本番に近い形)。結果 reports/eur_study.md"""
import sys; sys.path[:0] = [".", "tools"]
import numpy as np, pandas as pd, glob
from numba import njit
from fxpred import explore as ex, evolve
import study_eur as E
tt = E.tt


@njit(cache=True)
def sim(O, H, L, C, ei, side, atr, sl, trail, be, hold, step, cost):
    """ei: 入る15分足の番号。建値・追いかけは step 本ごとに更新 (4 = 1時間ごと、1 = 15分ごと)。1つずつ"""
    R = np.full(len(ei), np.nan); X = np.zeros(len(ei), np.int64); free = -1; n = len(O)
    for q in range(len(ei)):
        i, s, a = ei[q], side[q], atr[q]
        if i <= free or i >= n - 1: continue
        e = O[i]; stop = e - s * sl * a; best = e; nb = e; j = i
        while True:
            if (s == 1 and L[j] <= stop) or (s == -1 and H[j] >= stop):
                px = O[j] if (s == 1 and O[j] < stop) or (s == -1 and O[j] > stop) else stop; break
            if j - i + 1 >= hold or j >= n - 1: px = C[j]; break
            nb = max(nb, H[j]) if s == 1 else min(nb, L[j])
            if (j - i + 1) % step == 0:
                best = nb
                if be > 0 and s * (best - e) >= be * a: stop = max(stop, e) if s == 1 else min(stop, e)
                if trail > 0: stop = max(stop, best - trail * a) if s == 1 else min(stop, best + trail * a)
            j += 1
        R[q] = (s * (px - e) - cost) / (sl * a); X[q] = j; free = j
    return R, X


class Mk:
    def __init__(s, p):
        s.p, s.raw = p, E.m15(p); s.cost = E.PAIRS[p][2]
        d = ex.bars(tf=None, src=s.raw.resample("1h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()); s.d = d[d.atr > 0]
        s.A = np.maximum(s.d.atr.values, .05); s.T = s.d.index + pd.Timedelta("1h"); s.h = s.T.tz_convert("Asia/Tokyo").hour.values
        s.px = [s.raw[k].values.astype(float) for k in ("Open", "High", "Low", "Close")]; s.en = E.entries(s.d, 24)

    def go(s, sig, sl, trail, be=0, days=1, delay=0, cost=None, step=4, hours=(10, 25), swap=0., k=None):
        al = (s.h >= hours[0]) | (s.h < hours[1] - 24); k = np.flatnonzero((sig != 0) & al & (np.arange(len(sig)) >= 600)) if k is None else k
        t = s.T[k] + pd.Timedelta(minutes=delay); i = s.raw.index.searchsorted(t); ok = i < len(s.raw) - 1; ok[ok] &= (s.raw.index[i[ok]] - t[ok]) <= pd.Timedelta("2h"); k, i = k[ok], i[ok]
        R, X = sim(*s.px, i.astype(np.int64), sig[k].astype(np.int64), s.A[k], sl, trail, be, int(days * 96), step, (s.cost if cost is None else cost) / 100)
        m = np.isfinite(R); r = pd.DataFrame({"t": s.raw.index[i[m]], "x": s.raw.index[X[m]], "s": sig[k[m]], "R": R[m], "risk": sl * s.A[k[m]] * 100})
        if swap: r["R"] -= np.where(r.s < 0, swap * (r.x - r.t).dt.total_seconds() / 86400 / r.risk, 0)
        return r


def per(r):
    y = r.t.dt.year; g = r.groupby(y).R.sum(); q = [r.R[(y >= a) & (y < b)].mean() for a, b in ((0, 2012), (2012, 2020), (2020, 2100))]
    return f"{len(r)}回 1回 {r.R.mean():+.3f}R ({q[0]:+.2f}/{q[1]:+.2f}/{q[2]:+.2f}) t {tt(r.R):.2f} 勝率 {(r.R > 0).mean():.0%} 年 {(g > 0).sum()}/{len(g)}"


def daily(r, idx): return r.groupby(r.x.dt.floor("D")).R.sum().reindex(idx).fillna(0)
def sharpe(x): return x.mean() / x.std() * 252 ** .5
def dd(x): c = x.cumsum(); return (c - np.maximum.accumulate(c)).min()


M = {p: Mk(p) for p in E.PAIRS}
B55, MC = "55本の高安を抜けた向き", "MACDの0越え"
CAND = {"ユーロ円① 1時間足55本の抜け": ("EURJPY", B55, dict(sl=2, trail=3, be=0, days=1)), "ユーロ円② 1時間足MACDの0越え": ("EURJPY", MC, dict(sl=1, trail=4, be=2, days=1)),
        "ユーロドル (線に届かず) 2σから戻る": ("EURUSD", "2σから戻る (逆張り)", dict(sl=2, trail=3, be=0, days=1)), "ドル円 A部の形を1時間足で": ("USDJPY", "転換ライン (A部の形)", dict(sl=1, trail=4, be=2, days=1))}
BASE = {}
for nm, (p, en, kw) in CAND.items():
    m = M[p]; s = m.en[en].copy()
    if "2σ" in en: s = np.where(m.d.adx.values < 25, s, 0)
    b = BASE[nm] = m.go(s, **kw); print(f"\n### {nm}\n- 基本: {per(b)}・持つ時間の真ん中 {(b.x - b.t).median()}・損切り幅の真ん中 {b.risk.median():.0f}pips")
    print("- 見張りを15分ごとに:", per(m.go(s, **kw, step=1)))
    print("- 費用:", " / ".join(f"{c}pips {m.go(s, **kw, cost=c).R.mean():+.3f}R" for c in (0, .5, 1, 2, 3)))
    print("- 入るのが遅れた時:", " / ".join(f"{q}分 {m.go(s, **kw, delay=q).R.mean():+.3f}R" for q in (0, 15, 30, 60, 120)))
    print("- 売りに1日2pipsのスワップ払い:", per(m.go(s, **kw, swap=2.)))
    print("- 買いだけ:", per(b[b.s > 0])); print("- 売りだけ:", per(b[b.s < 0]))
    al = np.flatnonzero(((m.h >= 10) | (m.h < 1)) & (np.arange(len(s)) >= 600)); rg = np.random.default_rng(1); base = []
    n0 = int(((s != 0) & ((m.h >= 10) | (m.h < 1))).sum())
    for _ in range(300):
        k = np.sort(rg.choice(al, n0, replace=False)); q = np.zeros(len(s), np.int64); q[k] = rg.permutation(s[(s != 0)])[:n0] if n0 <= (s != 0).sum() else 1; base.append(m.go(q, **kw).R.mean())
    print(f"- 同じ数・同じ決済で適当に入った300回: 真ん中 {np.median(base):+.3f}R・一番良い {max(base):+.3f}R・本物以上は {np.mean(np.array(base) >= b.R.mean()):.1%}")
    nb = []
    for sl in (1, 1.5, 2, 2.5, 3):
        for tr in (2, 3, 4, 6):
            for dy in (.5, 1, 2):
                nb.append(m.go(s, sl=sl, trail=tr, be=kw["be"], days=dy))
    v = np.array([x.R.mean() for x in nb]); tv = np.array([tt(x.R) for x in nb]); print(f"- 決済を60通りにずらす: プラス {(v > 0).mean():.0%}・t の真ん中 {np.median(tv):.2f}・最低 {tv.min():.2f}")
    if en == B55:
        c, H, L = m.d.Close, m.d.High, m.d.Low; o = []
        for n in (20, 30, 40, 48, 55, 65, 80, 100, 120, 160):
            hi, lo = H.rolling(n).max().shift(), L.rolling(n).min().shift(); u, w = c > hi, c < lo; q = np.where(u & ~u.shift(fill_value=False), 1, np.where(w & ~w.shift(fill_value=False), -1, 0)); o.append(f"{n}本 {m.go(q, **kw).R.mean():+.3f}R")
        print("- 抜けの本数をずらす:", " / ".join(o))
    if en == MC:
        c = m.d.Close; o = []
        for a, z, g in ((6, 13, 5), (8, 17, 9), (10, 22, 8), (12, 26, 9), (15, 32, 11), (19, 39, 9), (24, 52, 18)):
            x = c.ewm(span=a).mean() - c.ewm(span=z).mean(); x = x - x.ewm(span=g).mean(); q = np.where((x > 0) & (x.shift() <= 0), 1, np.where((x < 0) & (x.shift() >= 0), -1, 0)); o.append(f"{a}/{z}/{g} {m.go(q, **kw).R.mean():+.3f}R")
        print("- MACDの長さをずらす:", " / ".join(o))
    for q in E.PAIRS:
        if q != p and "2σ" not in en: print(f"- 同じ形を{E.PAIRS[q][0]}で:", per(M[q].go(M[q].en[en], **kw)))
    y = b.groupby(b.t.dt.year).R.sum(); print("- 年ごと:", " ".join(f"{k % 100:02d}:{v_:+.0f}" for k, v_ in y.items()))
    R = b.R.values; rg = np.random.default_rng(2); per_y = int(len(R) / 22.9); nbk = max(per_y // 20, 1)
    w = np.array([np.concatenate([R[i:i + 20] for i in rg.integers(0, len(R) - 20, nbk)]) for _ in range(5000)]); ws = w.sum(1); ds = np.array([dd(x) for x in w])
    print(f"- 1年を5000回くじ引き (20回ずつの塊): 年の合計 真ん中 {np.median(ws):+.0f}R・悪い5% {np.quantile(ws, .05):+.0f}R・赤字の年 {(ws < 0).mean():.0%}・年の中の最大下落 真ん中 {np.median(ds):.0f}R 悪い5% {np.quantile(ds, .05):.0f}R・23年の最大下落 {dd(R):.0f}R")

print("\n### 毎年、過去の成績だけで作戦を選んだ場合 (2011年から前進)")
for p in E.PAIRS:
    r = pd.read_pickle(f"{E.CACHE}/grid_{p}_0.pkl"); Y = range(2004, 2027); S, N, Q = (np.array([[d.get(y, 0) for y in Y] for d in r[c]], float) for c in ("ys", "yn", "yq")); o = {1: [], 10: [], 50: []}
    for j in range(7, 23):
        s, n, q = S[:, :j].sum(1), N[:, :j].sum(1), Q[:, :j].sum(1); mu = s / np.maximum(n, 1); t = np.where(n > 100, mu / np.sqrt(np.maximum(q / np.maximum(n, 1) - mu ** 2, 1e-9)) * np.sqrt(n), -9); w = np.argsort(-t)
        for k in o: o[k].append((S[w[:k], j].sum(), N[w[:k], j].sum()))
    print(f"- {E.PAIRS[p][0]}: " + " / ".join(f"上位{k}個 翌年の1回 {sum(a for a, _ in v) / sum(b for _, b in v):+.3f}R・プラスの年 {sum(a > 0 for a, _ in v)}/{len(v)}" for k, v in o.items()) + f" (全部の平均 {S[:, 7:].sum() / N[:, 7:].sum():+.3f}R)")

print("\n### 今のドル円 (A部・B部) と組み合わせると")
D15 = evolve.prepare(E.m15("USDJPY")); cache = {}; idx = pd.date_range("2005-01-01", "2026-11-24", freq="B", tz="UTC")
AB = pd.concat([evolve.trades(D15, g, cache) for g in evolve.BENCH.values()]).rename(columns={"exit_utc": "x", "time_utc": "t"}); ab = daily(AB, idx); print(f"- 今の A部・B部: むらに対する利益 {sharpe(ab):.2f}・直近5年 {sharpe(ab[ab.index.year >= 2022]):.2f}")
for nm in BASE:
    x = daily(BASE[nm], idx); z = ab / ab.std() + x / x.std() * .7; print(f"- {nm}: 単独 {sharpe(x):.2f}・直近5年 {sharpe(x[x.index.year >= 2022]):.2f}・A部B部との相関 {np.corrcoef(ab, x)[0, 1]:+.2f}・足した時 {sharpe(z):.2f} (直近5年 {sharpe(z[z.index.year >= 2022]):.2f})")
a, b_ = (daily(BASE[k], idx) for k in list(BASE)[:2]); print(f"- ユーロ円①と②の相関 {np.corrcoef(a, b_)[0, 1]:+.2f}")
