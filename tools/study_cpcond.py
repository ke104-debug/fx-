"""2027-01-02 利用者『チャートパターンは成果が挙げられるから残っているんだと思う。条件下とかも含めてあらゆるパターンを調査して』。結果 reports/cpcond_study.md
9種類の形 (買い・売り対) とまとめ3つ × 足6つとまとめ2つ × 入り方3つ (抜け・戻り待ち・失敗の逆) × 決済4つ × 条件 (1つ・2つの組み合わせ)。3通貨まとめて。費用込み
探す 2004〜2016年 (150回以上) → 答え合わせ 2017〜2023年 (60回以上)。2024年からは封印。線は結果を見る前に固定:
 合格 = 両方の期間でプラス、かつ全期間の t が 偽の相場20個の最大を超える
 候補 = 探す期間の t 3以上・答え合わせの t 1.5以上・3通貨ともプラス。偽の相場でも同じ数え方をして数を比べる
python tools/study_cpcond.py scan 20 / show"""
import sys, os, inspect, pickle, itertools; sys.path[:0] = [".", "tools"]
import numpy as np, pandas as pd
from numba import njit
from multiprocessing import Pool
import study_forms as F, study_chartpatterns as CP
E = F.E; DIR = "/tmp/cpc"; os.makedirs(DIR, exist_ok=True); TF = {"5min": 288, "15min": 96, "30min": 48, "1h": 24, "4h": 6, "1D": 1}
src = inspect.getsource(CP.find.py_func).replace("def find(", "def find2(")
src = src.replace("K = 0; hh = tg = nk - lo; used[0] = q3", "K = 0; hh = tg = nk - lo; used[0] = q3; lv = nk").replace("hh = tg = n2 - L[q2]; used[2] = q3", "hh = tg = n2 - L[q2]; used[2] = q3; lv = n2").replace("hh = tg = max(H[t1], H[t2]) - min(L[q1], lo); used[1] = q3", "hh = tg = max(H[t1], H[t2]) - min(L[q1], lo); used[1] = q3; lv = max(H[t1], H[t2])")
src = src.replace("K = -1; hh", "K = -1; lv = 0.; hh").replace("c - min(L[q2], L[q3]) if K != 2 else c - L[q3])", "c - min(L[q2], L[q3]) if K != 2 else c - L[q3], lv, i - (q2 if K == 0 else q1))").replace("wd, c - L[q3])", "wd, c - L[q3], ln, i - x0)")
assert src.count("lv") == 5 and src.count("ln, i - x0") == 1; exec(src.replace("@njit(cache=True)", "@njit"))
KIND = CP.NAME[1]; SELL = CP.NAME[-1]; BASE = [(k,) for k in range(9)] + [(0, 1, 2), (3, 4), (5, 6, 7, 8), tuple(range(9))]; BN = [f"{a}/{b}" for a, b in zip(KIND, SELL)] + ["反転の形まとめ", "旗の形まとめ", "三角・箱まとめ", "全部の形"]
EN = ["抜けで入る", "戻りを待って入る", "失敗の逆に付く"]; EXN = ["高さ分で五分", "教科書の目標", "損は最後の谷・利2倍", "伸ばす"]
CN = ["8-10時", "10-15時", "15-18時", "18-22時", "22-25時", "1-8時", "20日の流れに順", "20日の流れに逆", "5日の流れに順", "5日の流れに逆", "荒い", "静か", "形が小さい", "形が中くらい", "形が大きい", "短い時間でできた", "長い時間でできた", "抜けの足が強い", "抜けの足が弱い", "線から離れて終わった", "線ぎりぎりで終わった", "1日の高値も更新", "1日の値幅の逆側", "RSI65以上", "RSI55未満", "MACDが味方", "MACDが逆", "2σの外", "平均線75の上", "平均線75の下", "月火", "木金"]


@njit(cache=True)
def sim2(O, H, L, C, ix, s, sl, tp, trail, be, hold):
    R = np.full(len(ix), np.nan); n = len(O)
    for q in range(len(ix)):
        i = ix[q] + 1
        if i >= n: continue
        e = O[i]; d = sl[q]; stop = e - s * d; best = e; px = np.nan; last = min(n - 1, i + hold - 1)
        for j in range(i, last + 1):
            if s * ((L[j] if s > 0 else H[j]) - stop) <= 0: px = O[j] if s * (O[j] - stop) < 0 else stop; break
            if tp[q] > 0 and s * ((H[j] if s > 0 else L[j]) - e) >= tp[q]: px = e + s * tp[q]; break
            b = H[j] if s > 0 else L[j]
            if s * (b - best) > 0: best = b
            if be > 0 and s * (best - e) >= be * d and s * (e - stop) > 0: stop = e
            if trail > 0 and s * (best - s * trail * d - stop) > 0: stop = best - s * trail * d
        if np.isnan(px):
            if last < i + hold - 1: continue
            px = C[last]
        R[q] = s * (px - e) / d
    return R


@njit(cache=True)
def later(O, H, L, C, A, ix, lv):
    """買いの形で、戻りを待つ足 / 失敗した足 (無ければ -1)"""
    a, b = np.full(len(ix), -1), np.full(len(ix), -1); n = len(C)
    for q in range(len(ix)):
        i = ix[q]; v = lv[q]; z = A[i]; t = False
        for j in range(i + 1, min(n - 1, i + 21)):
            if j <= i + 10 and C[j] < v - .3 * z: b[q] = j; break
            if L[j] <= v + .1 * z: t = True
            if t and C[j] > v + .1 * z and C[j] > O[j]: a[q] = j; break
    return a, b


def events(p, tf, seed):
    d5 = F.base(p); d5 = E.fake(d5, 3000 + seed) if seed else d5; g = d5.resample("1D", offset="22h") if tf == "1D" else d5.resample(tf); d = d5 if tf == "5min" else g.agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna(); per = TF[tf]; S = pd.Series
    O, H, L, C = (d[k].values.astype(float) for k in ("Open", "High", "Low", "Close")); pc = np.r_[O[0], C[:-1]]; tr = np.maximum(H, pc) - np.minimum(L, pc); A = np.maximum(S(tr).rolling(14, min_periods=1).mean().values, .03); c = S(C); cost = E.PAIRS[p][2] / 100
    w_ = pd.Timedelta(tf); h = (d.index + w_).tz_convert("Asia/Tokyo").hour.values; wd = d.index.dayofweek.values; yr = d.index.year.values; e20 = np.sign(c.ewm(span=max(20 * per, 20)).mean().diff(max(per, 1))).values; e5 = np.sign(c.ewm(span=max(5 * per, 5)).mean().diff(max(per // 2, 1))).values
    vol = (S(tr).rolling(max(per, 5)).mean() / S(tr).rolling(max(20 * per, 60)).mean()).values; hi, lo = S(H).rolling(max(per, 5)).max().values, S(L).rolling(max(per, 5)).min().values; pos = (C - lo) / np.maximum(hi - lo, 1e-9); ph, pl = S(H).rolling(max(per, 5)).max().shift().values, S(L).rolling(max(per, 5)).min().shift().values
    u = c.diff(); rsi = (100 - 100 / (1 + u.clip(lower=0).ewm(alpha=1 / 14).mean() / (-u.clip(upper=0)).ewm(alpha=1 / 14).mean())).values - 50; m = c.ewm(span=12).mean() - c.ewm(span=26).mean(); mh = (m - m.ewm(span=9).mean()).values; z = ((c - c.rolling(20).mean()) / c.rolling(20).std()).values; s75 = c.rolling(75).mean().values; out = []
    for s in (1, -1):
        X = (O, H, L, C) if s > 0 else (-O, -L, -H, -C)
        for w in (3, 6):
            o = find2(*X, A, w)
            if not o: continue
            k, ix, hh, tg, st, lv, du = (np.array(v) for v in zip(*o)); k = k.astype(int); ix = ix.astype(np.int64); st = np.maximum(st, .3 * A[ix]); ra, fa = later(*X, A, ix, lv); big = hh / A[ix]
            for en, (j, side) in enumerate(((ix, s), (ra, s), (fa, -s))):
                q = np.flatnonzero((j > 200) & (ix > max(21 * per if per > 1 else 60, 200)))
                if not len(q): continue
                i = j[q]; a = A[i]; H_, T_, ST = hh[q], tg[q], np.maximum(s * (C[i] - C[ix[q]]) + st[q], .3 * a) if en == 1 else st[q]
                if en == 2: T_, ST = H_, np.maximum(.5 * H_, .5 * a)
                R = np.stack([sim2(O, H, L, C, i, side, H_, H_, 0., 0., 300) - cost / H_, sim2(O, H, L, C, i, side, ST, T_, 0., 0., 300) - cost / ST, sim2(O, H, L, C, i, side, ST, 2 * ST, 0., 0., 300) - cost / ST, sim2(O, H, L, C, i, side, a, np.zeros(len(i)), 4., 2., 96) - cost / a], 1)
                v = side; hh_, body, far = h[i], np.abs(C[i] - O[i]) / a, s * (C[ix[q]] - s * lv[q]) / A[ix[q]] if s > 0 else (-C[ix[q]] - lv[q]) / A[ix[q]]; D = du[q] / w
                M = np.stack([(hh_ >= 8) & (hh_ < 10), (hh_ >= 10) & (hh_ < 15), (hh_ >= 15) & (hh_ < 18), (hh_ >= 18) & (hh_ < 22), (hh_ >= 22) | (hh_ < 1), (hh_ >= 1) & (hh_ < 8), v * e20[i] > 0, v * e20[i] < 0, v * e5[i] > 0, v * e5[i] < 0, vol[i] > 1.2, vol[i] < .8, big[q] < 2.5, (big[q] >= 2.5) & (big[q] < 4), big[q] >= 4, D < 4, D > 7,
                              body > .8, body < .4, far > .4, far < .1, v * (C[i] - (ph if v > 0 else pl)[i]) > 0, ((pos if v > 0 else 1 - pos)[i]) < .5, v * rsi[i] > 15, v * rsi[i] < 5, v * mh[i] > 0, v * mh[i] < 0, v * z[i] > 2, v * (C[i] - s75[i]) > 0, v * (C[i] - s75[i]) < 0, wd[i] < 2, (wd[i] == 3) | (wd[i] == 4)], 1)
                out.append((np.stack([k[q], np.full(len(q), en), np.full(len(q), side), yr[i], i], 1), R, M))
    if not out: return None
    return np.concatenate([v[0] for v in out]), np.concatenate([v[1] for v in out]), np.concatenate([v[2] for v in out]), d.index


PAIRC = [(i, j) for i, j in itertools.combinations(range(len(CN)), 2)]; TG = [(t,) for t in TF] + [("5min", "15min", "30min"), ("1h", "4h")]


def scan(seed):
    ev = {(p, t): events(p, t, seed) for p in E.PAIRS for t in TF}; rows = []; cnt = 0
    for tg in TG:
        Z = [(pi, *ev[p, t][:3]) for pi, p in enumerate(E.PAIRS) for t in tg if ev[p, t] is not None]; I = np.concatenate([z[1] for z in Z]); R = np.concatenate([z[2] for z in Z]); M = np.concatenate([z[3] for z in Z]).astype(np.float64); P = np.concatenate([np.full(len(z[1]), z[0]) for z in Z]); M = np.c_[np.ones(len(M)), M]; old = I[:, 3] < 2017
        for bi, b in enumerate(BASE):
            kb = np.isin(I[:, 0], b)
            for en in range(3):
                for sd in (0, 1, -1):
                    q0 = kb & (I[:, 1] == en) & ((I[:, 2] == sd) if sd else True)
                    if q0.sum() < 200: continue
                    for x in range(4):
                        q = q0 & np.isfinite(R[:, x]); r = np.clip(R[q, x], -3, 30); m, o = M[q], old[q]; st = []
                        for g in (o, ~o): mg, rg = m[g], r[g][:, None]; st += [mg.T @ mg, mg.T @ (mg * rg), mg.T @ (mg * rg ** 2)]
                        N1, S1, Q1, N2, S2, Q2 = st; T = lambda N, S, Q: S / np.sqrt(np.maximum(Q - S ** 2 / np.maximum(N, 1), 1e-9)); ok = (N1 >= 150) & (N2 >= 60); cnt += int(np.triu(ok).sum()); t1, t2, ta = T(N1, S1, Q1), T(N2, S2, Q2), T(N1 + N2, S1 + S2, Q1 + Q2)
                        g = np.triu(ok & (S1 > 0) & (S2 > 0) & (ta > 2.5)); pp = [(m[P[q] == i].T @ (m[P[q] == i] * r[P[q] == i][:, None])) for i in range(3)] if g.any() else None
                        for i, j in zip(*np.nonzero(g)): rows.append((tg, bi, en, sd, x, i - 1, j - 1, N1[i, j], S1[i, j] / N1[i, j], t1[i, j], N2[i, j], S2[i, j] / N2[i, j], t2[i, j], ta[i, j], *[pp[k][i, j] for k in range(3)]))
    r = pd.DataFrame(rows, columns=["tg", "b", "en", "sd", "x", "c1", "c2", "n1", "R1", "t1", "n2", "R2", "t2", "t", "U", "D", "J"]); pickle.dump((cnt, r), open(f"{DIR}/{seed}.pkl", "wb")); return seed, cnt, len(r), round(float(r.t.max()), 2) if len(r) else 0, int(cand(r).sum())


def cand(r): return (r.t1 >= 3) & (r.t2 >= 1.5) & (r[["U", "D", "J"]].min(axis=1) > 0)


def nm(v): return f"{'+'.join(v.tg)} | {BN[v.b]} | {EN[v.en]} | { {0: '両方', 1: '買い', -1: '売り'}[v.sd]} | {EXN[v.x]} | {' & '.join(sorted({CN[c] for c in (v.c1, v.c2) if c >= 0})) or '条件なし'}"


if __name__ == "__main__":
    if sys.argv[1] == "scan":
        with Pool(2) as P:
            for v in P.imap_unordered(scan, range(int(sys.argv[2]) + 1)): print(v, flush=True)
    else:
        import glob
        cnt, r = pickle.load(open(f"{DIR}/0.pkl", "rb")); fk = [pickle.load(open(f, "rb"))[1] for f in glob.glob(DIR + "/*.pkl") if not f.endswith("/0.pkl")]; print("本物で調べた数", cnt, "・偽", len(fk), "個の一番良い t", sorted(round(f.t.max(), 2) for f in fk))
        for t in (3, 3.5, 4, 4.5, 5): print(f"  t {t}以上: 本物 {(r.t >= t).sum()}・偽の平均 {np.mean([(f.t >= t).sum() for f in fk]):.0f}・最大 {max((f.t >= t).sum() for f in fk)}")
        k = r[cand(r)]; print("候補: 本物", len(k), "・偽", sorted(int(cand(f).sum()) for f in fk)); f_ = lambda v: f"- t{v.t:.2f} {nm(v)} | 探す {int(v.n1)}回 {v.R1:+.3f}R t{v.t1:.1f} → 答え合わせ {int(v.n2)}回 {v.R2:+.3f}R t{v.t2:.1f} | 通貨の合計 ドル円{v.U:+.0f} ユーロドル{v.D:+.0f} ユーロ円{v.J:+.0f}"
        print("\n### 全期間の t の上位35"); [print(f_(v)) for v in r.sort_values("t", ascending=False).head(35).itertuples()]; print("\n### 候補の上位35 (答え合わせの t の順)"); [print(f_(v)) for v in k.sort_values("t2", ascending=False).head(35).itertuples()]
        for c, L in (("b", BN), ("en", EN), ("x", EXN)): print(c, k[c].map(lambda i: L[i]).value_counts().to_dict())
        print("条件", pd.concat([k.c1, k.c2[k.c2 != k.c1]]).map(lambda i: CN[int(i)] if i >= 0 else "なし").value_counts().head(14).to_dict()); print("足", k.tg.map("+".join).value_counts().to_dict())
