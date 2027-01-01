"""2027-01-01 利用者『これと似たようなタイミングや形の傾向で期待値が高いものを徹底的に洗い出してみて』。結果 reports/forms_study.md
python tools/study_forms.py scan 20 → 本物と偽の相場20個を総当たり (/tmp/forms)。python tools/study_forms.py report
形 × 向き (付く・逆らう) × 買い/売り/両方 × 時間・暦 × 場面 (0〜2個) × 足 (5分・15分・1時間・4時間) × 決済5つ。2004〜2023年だけ (2024年からは封印)
合格の線 (結果を見る前に固定): 回数 200以上 (4時間足は100)・3期間ともプラス・年7割以上プラス・同じ時刻に適当に入るより良い・
  t と『適当との差の t』の小さい方が、偽の相場20個の最大値を超える (場面1つまで と 2つ を別々に数える)"""
import sys, os, pickle, itertools; sys.path[:0] = [".", "tools"]
import numpy as np, pandas as pd
from numba import njit
from multiprocessing import Pool
from fxpred import lab_tests as lt, gotobi_live as gl
import study_eur as E
DIR = "/tmp/forms"; os.makedirs(DIR, exist_ok=True)
EX = {"五分 (損1.5・利1.5)": (1.5, 1.5, 0, 0, 24), "伸ばす (損1・2で建値・4で追う)": (1, 0, 4, 2, 96), "損1・利2": (1, 2, 0, 0, 48), "損2・利1": (2, 1, 0, 0, 48), "損2・時間 12本": (2, 0, 0, 0, 12)}
TFS = {"5min": 288, "15min": 96, "1h": 24, "4h": 6}
CTX = ["20日の流れに順", "20日の流れに逆", "荒い", "静か", "24時間の端へ向かう", "24時間の端から戻る", "RSIが味方", "RSIが逆", "2σの外へ", "2σの反対側から"]
TIME = ["いつでも", "8-10時", "10-15時", "15-18時", "18-22時", "22-25時", "1-5時", "五十日", "月末3日", "月曜", "金曜"]


def base(p="USDJPY", full=False):
    f = f"{DIR}/{p}_5m.pkl"
    if not os.path.exists(f):
        from fxpred import m1data
        d = m1data.resample(E.filled(p), "5min")[["Open", "High", "Low", "Close"]] * E.PAIRS[p][1]; k = d.index.tz_convert("America/New_York")
        d[~((k.dayofweek == 5) | ((k.dayofweek == 4) & (k.hour >= 17)) | ((k.dayofweek == 6) & (k.hour < 17)))].to_pickle(f)
    d = pd.read_pickle(f); return d if full else lt.open_part(d)


@njit(cache=True)
def outcomes(O, H, L, C, A, s, sl, tp, trail, be, hold, cost):
    """どの足で合図が出ても、次の始値で入った時の R と終わる足"""
    n = len(O); R = np.full(n, np.nan); X = np.zeros(n, np.int64)
    for i in range(n - 2):
        a = A[i]; e = O[i + 1]; stop = e - s * sl * a; best = e; px = np.nan; j = i + 1; last = min(n - 1, i + hold)
        while j <= last:
            if s * ((L[j] if s > 0 else H[j]) - stop) <= 0: px = O[j] if s * (O[j] - stop) < 0 else stop; break
            if tp > 0 and s * ((H[j] if s > 0 else L[j]) - (e + s * tp * a)) >= 0: px = e + s * tp * a; break
            b = H[j] if s > 0 else L[j]
            if s * (b - best) > 0: best = b
            if be > 0 and s * (best - e) >= be * a and s * (e - stop) > 0: stop = e
            if trail > 0 and s * (best - s * trail * a - stop) > 0: stop = best - s * trail * a
            j += 1
        if j > last:
            if last < i + hold: continue
            j = last; px = C[j]
        R[i] = (s * (px - e) - cost[i]) / (sl * a); X[i] = j
    return R, X


@njit(cache=True)
def chart(O, H, L, C, A):
    """ダブル・三尊・フラッグ・ペナント (買いの形)。山と谷は前後3本、3本後に確定してから使う"""
    n = len(C); g = np.zeros((4, n), np.bool_); P = np.zeros(8, np.int64); Q = np.zeros(8, np.int64); used = np.full(4, -1)
    for i in range(40, n):
        j = i - 3; ph = pl = True
        for k in range(j - 3, j + 4):
            if H[k] > H[j]: ph = False
            if L[k] < L[j]: pl = False
        if ph: P[:-1] = P[1:].copy(); P[-1] = j
        if pl: Q[:-1] = Q[1:].copy(); Q[-1] = j
        if P[-3] == 0 or Q[-3] == 0: continue
        a = A[i]; q1, q2, q3 = Q[-3], Q[-2], Q[-1]; t1 = t2 = -1
        for p in P:
            if q2 < p < q3 and (t2 < 0 or H[p] > H[t2]): t2 = p
            if q1 < p < q2 and p > 0 and (t1 < 0 or H[p] > H[t1]): t1 = p
        if t2 > 0 and i - q3 <= 30:
            if abs(L[q2] - L[q3]) <= .5 * a and used[0] != q3 and H[t2] - max(L[q2], L[q3]) >= 1.5 * a and C[i] > H[t2]: g[0, i] = True; used[0] = q3
            if t1 > 0 and L[q2] < min(L[q1], L[q3]) - .5 * a and abs(L[q1] - L[q3]) <= a and used[1] != q3:
                if C[i] > H[t2] + (H[t2] - H[t1]) / (t2 - t1) * (i - t2): g[1, i] = True; used[1] = q3
        p1, p2 = P[-2], P[-1]
        if H[p2] < H[p1] and i - p1 <= 40 and H[p1] - L[max(0, p1 - 12):p1 + 1].min() >= 3 * a:
            z = (H[p2] - H[p1]) / (p2 - p1)
            if Q[-2] > p1 and C[i] > H[p2] + z * (i - p2) and C[i - 1] <= H[p2] + z * (i - 1 - p2):
                k = 2 if L[Q[-1]] < L[Q[-2]] else 3
                if used[k] != p2: g[k, i] = True; used[k] = p2
    return g


def forms(O, H, L, C, A, per):
    """買いの形だけ。売りは上下を裏返して同じものを呼ぶ"""
    s = lambda v, k=1: np.r_[np.full(k, np.nan), v[:-k]]; S = pd.Series
    b, r = np.abs(C - O), np.maximum(H - L, 1e-9); up = C > O; lw, uw = np.minimum(O, C) - L, H - np.maximum(O, C)
    O1, C1, H1, L1, b1, O2, C2, b2 = s(O), s(C), s(H), s(L), s(b), s(O, 2), s(C, 2), s(b, 2); f = {}
    f["明けの明星"] = (C2 < O2) & (b2 > .6 * A) & (b1 < .3 * A) & up & (b > .4 * A) & (C > (O2 + C2) / 2)
    f["包み足"] = (C1 < O1) & up & (C >= O1) & (O <= C1) & (b > b1) & (b > .3 * A)
    f["ピンバー"] = (lw >= .6 * r) & (lw >= 2 * b) & (uw <= .2 * r) & (r > .7 * A)
    f["大きなピンバー"] = (lw >= .6 * r) & (r > 1.5 * A)
    f["三兵"] = up & (C1 > O1) & (C2 > O2) & (np.minimum(np.minimum(b, b1), b2) > .3 * A)
    f["大きい足"] = up & (b >= 1. * A) & (b < 2 * A); f["とても大きい足"] = up & (b >= 2 * A); f["高値引けの大きい足"] = up & (b >= A) & (uw <= .1 * r)
    f["小さい足の連続"] = S((up & (b < .5 * A)).astype(float)).rolling(4).sum().values == 4; f["5本連続"] = S(up.astype(float)).rolling(5).sum().values == 5; f["8本連続"] = S(up.astype(float)).rolling(8).sum().values == 8
    f["はらみ足の抜け"] = (H1 < s(H, 2)) & (L1 > s(L, 2)) & (C > s(H, 2))
    nr = S(H - L).rolling(7).min().values; f["縮みの後の抜け"] = (s(r) <= s(nr)) & (C > H1) & up
    for n_, w in (("20本", 20), ("1日", per), ("5日", 5 * per)):
        hi, lo = S(H).rolling(w).max().shift().values, S(L).rolling(w).min().shift().values
        x = C > hi; f[f"{n_}高値の抜け"] = x & ~(s(x.astype(float)) > 0); f[f"{n_}安値のだまし"] = (L < lo) & (C > lo) & up
    f["全戻し"] = (C1 < O1) & (b1 >= A) & (C > O1); q = np.round(C * 2) / 2; f["大台 (50銭) の上抜け"] = (C > np.floor(C * 2) / 2) & (np.floor(C * 2) > np.floor(C1 * 2)) & (np.abs(C - q) < .25)
    for k, v in zip(("ダブルボトム", "逆三尊", "上昇フラッグ", "上昇ペナント"), chart(O, H, L, C, A)): f[k] = v
    return {k: np.asarray(v, bool) for k, v in f.items()}


@njit(cache=True)
def scan(ix, sd, M, T, pairs, R, X, B, yr, nmin):
    """ix: 合図の足 (時刻順)、sd: 向き (0 買い 1 売り)。M: 場面×合図、T: 時間×合図。R/X/B: 決済×向き×足。戻り値 1行 = [場面1, 場面2, 時間, 決済, 回数, 平均, 勝率, t, 差のt, p1, p2, p3, 年の割合]"""
    out = []; n = len(ix)
    for c in range(len(pairs)):
        a, b = pairs[c]
        for t in range(T.shape[0]):
            keep = np.empty(n, np.int64); m = 0
            for q in range(n):
                if (a < 0 or M[a, q]) and (b < 0 or M[b, q]) and T[t, q]: keep[m] = q; m += 1
            if m < nmin: continue
            for e in range(R.shape[0]):
                free = -1; k = 0; s = ss = d = dd = 0.; w = 0; P = np.zeros(3); N = np.zeros(3); Y = np.zeros(20)
                for z in range(m):
                    q = keep[z]; i = ix[q]
                    if i < free: continue
                    v = R[e, sd[q], i]
                    if not np.isfinite(v): continue
                    free = X[e, sd[q], i]; u = v - B[e, sd[q], i]; k += 1; s += v; ss += v * v; d += u; dd += u * u; w += v > 0; y = yr[i]; Y[y] += v; g = 0 if y < 7 else 1 if y < 13 else 2; P[g] += v; N[g] += 1
                if k < nmin or N.min() < 20: continue
                mu, du = s / k, d / k; t1 = mu / np.sqrt(max(ss / k - mu * mu, 1e-12)) * np.sqrt(k); t2 = du / np.sqrt(max(dd / k - du * du, 1e-12)) * np.sqrt(k)
                out.append((float(a), float(b), float(t), float(e), float(k), mu, w / k, t1, t2, P[0] / N[0], P[1] / N[1], P[2] / N[2], (Y > 0).mean()))
    return out


def prepare(d5, tf, cost_mult=1., pip=.5, delay=0):
    d = d5 if tf == "5min" else d5.resample(tf).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna(); per = TFS[tf]
    O, H, L, C = (d[k].values.astype(float) for k in ("Open", "High", "Low", "Close")); pc = np.r_[O[0], C[:-1]]; S = pd.Series
    tr = np.maximum(H, pc) - np.minimum(L, pc); A = np.maximum(S(tr).rolling(14, min_periods=1).mean().values, .03); c = S(C)
    jt = (d.index + pd.Timedelta(tf)).tz_convert("Asia/Tokyo"); h = jt.hour.values; cost = np.where((h >= 3) & (h < 8), 1.5, pip) * cost_mult / 100
    R, X = np.zeros((len(EX), 2, len(C))), np.zeros((len(EX), 2, len(C)), np.int64)
    for e, p in enumerate(EX.values()):
        for k, s in enumerate((1, -1)): R[e, k], X[e, k] = outcomes(O, H, L, C, A, s, *map(float, p[:4]), p[4], cost)
    if delay: R = np.concatenate([R[:, :, delay:], np.full(R.shape[:2] + (delay,), np.nan)], 2); X = np.concatenate([X[:, :, delay:], np.zeros(X.shape[:2] + (delay,), np.int64)], 2)
    B = np.zeros_like(R); yr = np.clip(d.index.year.values - 2004, 0, 19)
    blk = h * 3 + (yr >= 7) + (yr >= 13)                                  # 同じ時刻・同じ期間に、同じ向きで適当に入った時の平均
    for e in range(len(EX)):
        for k in range(2): B[e, k] = S(R[e, k]).groupby(blk).transform("mean").values
    e20 = c.ewm(span=20 * per).mean(); tr20 = np.sign(e20.diff(per).fillna(0).values); vol = (S(tr).rolling(per).mean() / S(tr).rolling(20 * per).mean()).values
    hi, lo = S(H).rolling(per).max().values, S(L).rolling(per).min().values; pos = (C - lo) / np.maximum(hi - lo, 1e-9)
    u = c.diff(); rsi = (100 - 100 / (1 + u.clip(lower=0).ewm(alpha=1 / 14).mean() / (-u.clip(upper=0)).ewm(alpha=1 / 14).mean())).values - 50; z = ((c - c.rolling(20).mean()) / c.rolling(20).std()).values
    M = [np.array([s * tr20 > 0, s * tr20 < 0, vol > 1.2, vol < .8, (pos > .8) if s > 0 else (pos < .2), (pos < .2) if s > 0 else (pos > .8), s * rsi > 0, s * rsi < 0, s * z > 2, s * z < -2]) for s in (1, -1)]
    day = (jt - pd.Timedelta("7h")).tz_localize(None).normalize(); ud = pd.DatetimeIndex(np.unique(day)); wd = ud[ud.dayofweek < 5]
    gt = np.asarray(day.isin([x for x in wd if gl.is_gotobi(x)])); rk = S(1, index=wd).groupby([wd.year, wd.month]).cumcount(ascending=False); me = np.asarray(day.isin(wd[rk.values < 3]))
    T = np.array([np.ones(len(C), bool), (h >= 8) & (h < 10), (h >= 10) & (h < 15), (h >= 15) & (h < 18), (h >= 18) & (h < 22), (h >= 22) | (h < 1), (h >= 1) & (h < 5), gt, me, day.dayofweek == 0, day.dayofweek == 4])
    F = [forms(O, H, L, C, A, per), forms(-O, -L, -H, -C, A, per)]; warm = np.arange(len(C)) >= 25 * per
    return dict(d=d, R=R, X=X, B=B, yr=yr, M=M, T=T, F=F, warm=warm)


def signals(q, form, way, sides):
    """合図の足と向き。way 1 = 形のとおり、-1 = 逆らう"""
    a = [np.flatnonzero(q["F"][k][form] & q["warm"]) for k in (0, 1)]; u = [(a[k], k if way > 0 else 1 - k) for k in (0, 1)]; u = [v for v in u if sides == "両方" or v[1] == (0 if sides == "買い" else 1)]
    ix, sd = np.concatenate([v[0] for v in u]), np.concatenate([np.full(len(v[0]), v[1]) for v in u]); o = np.argsort(ix, kind="stable"); ix, sd = ix[o], sd[o]
    return ix, sd, np.where(sd == 0, q["M"][0][:, ix], q["M"][1][:, ix]), q["T"][:, ix]


ONE = [(-1, -1)] + [(i, -1) for i in range(len(CTX))]
TWO = [(i, j) for i, j in itertools.combinations(range(len(CTX)), 2) if (i, j) not in {(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)}]
COL = ["a", "b", "t_", "e", "n", "R", "win", "t", "tx", "p1", "p2", "p3", "yr"]


def good(r): return (r[["p1", "p2", "p3"]].min(axis=1) > 0) & (r.yr >= .7) & (r.R > 0)


def one(seed):
    d5 = base(); d5 = E.fake(d5, 1000 + seed) if seed else d5; res = []; cnt = [0, 0]
    for tf in TFS:
        q = prepare(d5, tf)
        for form in q["F"][0]:
            for way in (1, -1):
                for sides in ("買い", "売り", "両方"):
                    ix, sd, M, T = signals(q, form, way, sides)
                    if len(ix) < 100: continue
                    o = scan(ix, sd.astype(np.int64), M, T, np.array(ONE + TWO), q["R"], q["X"], q["B"], q["yr"], 100 if tf == "4h" else 200)
                    if not o: continue
                    r = pd.DataFrame(o, columns=COL); cnt[0] += int((r.b < 0).sum()); cnt[1] += int((r.b >= 0).sum()); r = r[good(r) & (r[["t", "tx"]].min(axis=1) > 2)]; res.append(r.assign(tf=tf, form=form, way=way, sides=sides))
    r = pd.concat(res, ignore_index=True); r["m"] = r[["t", "tx"]].min(axis=1); pickle.dump((cnt, r), open(f"{DIR}/r_{seed}.pkl", "wb"))
    return seed, cnt, [round(float(r[k].m.max()), 2) if k.any() else 0 for k in (r.b < 0, r.b >= 0)], [int((r[k].m > 3.5).sum()) for k in (r.b < 0, r.b >= 0)]


if __name__ == "__main__" and sys.argv[1] == "scan":
    base()
    with Pool(2) as P:
        for v in P.imap_unordered(one, range(int(sys.argv[2]) + 1)): print(v, flush=True)
