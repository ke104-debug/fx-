"""2027-01-01 利用者『時間足ごとに分けてチャートパターンの的中率調べて』。結果 reports/chartpatterns_study.md
ドル円・ユーロドル・ユーロ円 2004〜2023年 (2024年からは封印)。1分・5分・15分・30分・1時間・4時間・日足。決め方は結果を見る前に固定:
- 山と谷: 前後 w本より高い・低い点 (w = 3 小さめ・6 大きめ)。w本後に確定してから使う。線を終値で抜けた次の足の始値で入る。形の高さは 1.5A 以上 (A = 14本の平均の値幅)
- 的中 ① 五分: 抜けた向きへ、形の高さ H だけ先に進んだら的中・先に H だけ逆へ行ったら外れ (癖が無ければ 50%)
- 的中 ② 教科書: 目標 H (フラッグ・ペナントは旗ざおの長さ)・損切り 形の最後の谷/山。300本で決着しなければ数えない。1本の中で両方に触れたら外れ
- 比べる相手: 同じ時刻・同じ向き・同じ幅 (A の何倍か) で適当に入った10回ずつ"""
import sys; sys.path[:0] = [".", "tools"]
import numpy as np, pandas as pd
from numba import njit
from multiprocessing import Pool
from fxpred import lab_tests as lt, m1data
import study_eur as E
TF = ["1min", "5min", "15min", "30min", "1h", "4h", "1D"]
NAME = {1: ["ダブルボトム", "トリプルボトム", "逆三尊", "上昇フラッグ", "上昇ペナント", "上昇三角形", "対称三角形の上抜け", "下降ウェッジの上抜け", "ボックスの上抜け"],
        -1: ["ダブルトップ", "トリプルトップ", "三尊", "下降フラッグ", "下降ペナント", "下降三角形", "対称三角形の下抜け", "上昇ウェッジの下抜け", "ボックスの下抜け"]}


@njit(cache=True)
def find(O, H, L, C, A, w):
    """買いの形。戻り値 [(種類, 足, 高さH, 教科書の目標, 損切りまで)]"""
    n = len(C); out = []; P = np.zeros(8, np.int64); Q = np.zeros(8, np.int64); used = np.full(9, -1)
    for i in range(20 * w, n - 1):
        j = i - w; ph = pl = True
        for k in range(j - w, j + w + 1):
            if H[k] > H[j]: ph = False
            if L[k] < L[j]: pl = False
        if ph: P[:-1] = P[1:].copy(); P[-1] = j
        if pl: Q[:-1] = Q[1:].copy(); Q[-1] = j
        if P[0] == 0 or Q[0] == 0: continue
        a = A[i]; c = C[i]; q1, q2, q3 = Q[-3], Q[-2], Q[-1]; p1, p2 = P[-2], P[-1]; t1 = t2 = -1
        for p in P:
            if q2 < p < q3 and (t2 < 0 or H[p] > H[t2]): t2 = p
            if q1 < p < q2 and (t1 < 0 or H[p] > H[t1]): t1 = p
        K = -1; hh = tg = 0.; st = L[q3]
        if t2 > 0 and i - q3 <= 10 * w:
            nk = H[t2]; lo = min(L[q2], L[q3])
            if t1 > 0 and nk - lo >= 1.5 * a:
                n2 = H[t2] + (H[t2] - H[t1]) / (t2 - t1) * (i - t2)
                if L[q2] < min(L[q1], L[q3]) - .5 * a and abs(L[q1] - L[q3]) <= a and abs(H[t1] - H[t2]) <= 1.5 * a and n2 - max(L[q1], L[q3]) >= a and n2 - L[q2] >= 1.5 * a and c > n2 and used[2] != q3: K = 2; hh = tg = n2 - L[q2]; used[2] = q3
                elif max(L[q1], L[q2], L[q3]) - min(L[q1], L[q2], L[q3]) <= .6 * a and abs(H[t1] - H[t2]) <= 1.5 * a and c > max(H[t1], H[t2]) and used[1] != q3: K = 1; hh = tg = max(H[t1], H[t2]) - min(L[q1], lo); used[1] = q3
            if K < 0 and abs(L[q2] - L[q3]) <= .5 * a and nk - max(L[q2], L[q3]) >= 1.5 * a and c > nk and used[0] != q3 and used[1] != q3 and used[2] != q3:
                m = L[max(0, q2 - 6 * w):q2].max()
                if m > nk - .5 * a or H[max(0, q2 - 6 * w):q2].max() > nk: K = 0; hh = tg = nk - lo; used[0] = q3      # 下げてきた後に出たものだけ
            if K >= 0: out.append((K, i, hh, tg, c - min(L[q2], L[q3]) if K != 2 else c - L[q3]))
        # 線2本の形: 直近の山2つ・谷2つ
        if p2 > p1 and i - p1 <= 16 * w and q3 > q2 and q3 > p1 and q2 > p1 - 6 * w and i - p2 <= 8 * w:
            sh = (H[p2] - H[p1]) / (p2 - p1); sl = (L[q3] - L[q2]) / (q3 - q2); ln = H[p2] + sh * (i - p2); l0 = H[p2] + sh * (i - 1 - p2)
            if c > ln and C[i - 1] <= l0:
                x0 = min(p1, q2); wd = max(H[p1] - (L[q2] + sl * (p1 - q2)), H[p2] - (L[q3] + sl * (p2 - q3)))
                if wd >= 1.5 * a:
                    dh, dl = H[p2] - H[p1], L[q3] - L[q2]; f = .5 * a; pole = H[p1] - L[max(0, p1 - 4 * w):p1 + 1].min(); k = -1
                    if pole >= 3 * a and pole >= 1.5 * wd and dh < -.2 * a: k = 3 if dl < -.2 * a else 4 if dl > .2 * a else -1
                    if k < 0:
                        if abs(dh) <= f and dl > f: k = 5
                        elif dh < -f and dl > f: k = 6
                        elif dh < -f and dl < -.2 * a and sl > sh * .7: k = 7
                        elif abs(dh) <= f and abs(dl) <= f: k = 8
                    if k >= 0 and used[k] != p2: used[k] = p2; out.append((k, i, wd, pole if k in (3, 4) else wd, c - L[q3]))
    return out


@njit(cache=True)
def race(O, H, L, ix, s, up, dn, lim=300):
    """次の始値から、up 進むのが先なら 1・dn 戻るのが先なら 0・決着しなければ -1"""
    r = np.full(len(ix), -1, np.int64); n = len(O)
    for q in range(len(ix)):
        i = ix[q] + 1
        if i >= n: continue
        e = O[i]
        for j in range(i, min(n, i + lim)):
            if (e - L[j] if s > 0 else H[j] - e) >= dn[q]: r[q] = 0; break
            if (H[j] - e if s > 0 else e - L[j]) >= up[q]: r[q] = 1; break
    return r


def load(p, tf):
    if tf == "1min": d = lt.open_part(E.filled(p))[["Open", "High", "Low", "Close"]] * E.PAIRS[p][1]; k = d.index.tz_convert("America/New_York"); return d[~((k.dayofweek == 5) | ((k.dayofweek == 4) & (k.hour >= 17)) | ((k.dayofweek == 6) & (k.hour < 17)))]
    import study_forms as F
    d = F.base(p)
    if tf == "5min": return d
    g = d.resample("1D", offset="22h") if tf == "1D" else d.resample(tf)
    return g.agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()


def one(a):
    p, tf = a; d = load(p, tf); O, H, L, C = (d[k].values.astype(float) for k in ("Open", "High", "Low", "Close")); pc = np.r_[O[0], C[:-1]]; cost = E.PAIRS[p][2] / 100
    A = np.maximum(pd.Series(np.maximum(H, pc) - np.minimum(L, pc)).rolling(14, min_periods=1).mean().values, .005 if tf == "1min" else .02); h = d.index.hour.values if tf != "1D" else np.zeros(len(d), int); yr = d.index.year.values
    g = np.random.default_rng(abs(hash((p, tf))) % 2**32 if False else sum(map(ord, p + tf))); by = {x: np.flatnonzero((h == x) & (np.arange(len(C)) > 200)) for x in np.unique(h)}; res = []
    for w in (3, 6):
        for s in (1, -1):
            o = find(O, H, L, C, A, w) if s > 0 else find(-O, -L, -H, -C, A, w)
            if not o: continue
            k, ix, hh, tg, st = (np.array(v) for v in zip(*o)); st = np.maximum(st, .3 * A[ix])
            r1, r2 = race(O, H, L, ix, s, hh, hh), race(O, H, L, ix, s, tg, st); b1, b2 = [], []
            for _ in range(10):
                z = np.array([by[x][g.integers(len(by[x]))] for x in h[ix]]); f = A[z] / A[ix]; b1.append(race(O, H, L, z, s, hh * f, hh * f)); b2.append(race(O, H, L, z, s, tg * f, st * f))
            b1, b2 = np.array(b1), np.array(b2); m = lambda b: np.where((b >= 0).any(0), np.where(b >= 0, b, 0).sum(0) / np.maximum((b >= 0).sum(0), 1), np.nan)
            res.append(pd.DataFrame(dict(pair=p, tf=tf, w=w, s=s, k=k.astype(int), y=yr[ix], day=d.index[ix].floor("D"), r1=r1, r2=r2, b1=m(b1), b2=m(b2), H=hh * 100, be2=(st + cost) / (st + tg), R=np.where(r2 == 1, tg, -st) / st - cost / st, c1=cost / hh)))
    return pd.concat(res)


if __name__ == "__main__":
    import study_forms as F
    for p in E.PAIRS: F.base(p)
    with Pool(2) as P: d = pd.concat(P.map(one, [(p, t) for t in TF for p in E.PAIRS], chunksize=1))
    d["name"] = [NAME[s][k] for s, k in zip(d.s, d.k)]; d.to_pickle("/tmp/cp.pkl"); print(len(d), d.groupby(["tf", "w"]).size().unstack().reindex(TF).to_string())
