"""2027-01-02 利用者『画像のようなトンカチや、何かしらの組み合わせでのパターンの調査がいる。あらゆるパターンを調べてみて』。結果 reports/combos_study.md
部品 (ローソク足・チャートの形・指標) を1つずつと、2つずつの全部の組み合わせ (3本以内にそろう・同じ向き) × 付く/逆らう × 買い/売り/両方 × 時間帯 × 20日の流れ × 5つの足 × 決済3つ
探すのはドル円 2004〜2023年だけ。答え合わせは、探すのに使っていないユーロ円・ユーロドル。2024年からは封印。結果を見る前に固定した線:
 合格 = ドル円で 3期間ともプラス・年7割プラス・t と『適当との差の t』の小さい方が、偽の相場10個の最大を超える
 候補 = ドル円で 3 以上、かつ ユーロ円・ユーロドルとも費用込みプラスで、2つを合わせた t が 2 以上。偽の相場でも同じ数え方をして、候補の数を比べる
python tools/study_combos.py scan 10 / single"""
import sys, os, pickle, itertools; sys.path[:0] = [".", "tools"]
import numpy as np, pandas as pd
from multiprocessing import Pool
import study_forms as F, study_chartpatterns as CP
E = F.E; DIR = "/tmp/combos"; os.makedirs(DIR, exist_ok=True)
F.TFS = {"5min": 288, "15min": 96, "30min": 48, "1h": 24, "4h": 6}
F.EX = {k: v for k, v in list(F.EX.items())[:3]}; EX = list(F.EX); CT = np.array([(-1, -1), (0, -1), (1, -1)]); TM = F.TIME[:7]
SELL = {"カラカサ (下げた後・長い下ひげ)": "トンカチ型の流れ星 (上げた後・長い上ひげ)", "トンカチ (下げた後・長い上ひげ)": "首吊り線 (上げた後・長い下ひげ)", "トンボ (下ひげの十字)": "墓石 (上ひげの十字)", "明けの明星": "宵の明星", "陽の包み足": "陰の包み足", "陽のはらみ": "陰のはらみ",
        "切り込み線": "かぶせ線", "毛抜き底": "毛抜き天井", "赤三兵": "黒三兵", "大陽線": "大陰線", "丸坊主の陽線": "丸坊主の陰線", "小陽線の連続": "小陰線の連続", "陽線5本連続": "陰線5本連続", "上げ三法": "下げ三法", "はらみの上抜け": "はらみの下抜け", "両側を包む陽線": "両側を包む陰線", "20本安値のだまし": "20本高値のだまし",
        "20本高値の抜け": "20本安値の抜け", "1日高値の抜け": "1日安値の抜け", "縮みの後の上抜け": "縮みの後の下抜け", "十字の後の陽線": "十字の後の陰線", "全戻しの陽線": "全戻しの陰線", "RSI50上抜け": "RSI50割れ", "RSI30から戻る": "RSI70から戻る", "MACDゴールデンクロス": "MACDデッドクロス",
        "SMA20上抜け": "SMA20割れ", "平均線20/75の上向き交差": "平均線20/75の下向き交差", "-2σタッチ": "+2σタッチ", "+2σを終値で超える": "-2σを終値で割る", "一目の雲の上抜け": "一目の雲の下抜け", "ストキャス20から上向き": "ストキャス80から下向き", "平均線20への押し目": "平均線20への戻り", **dict(zip(CP.NAME[1], CP.NAME[-1]))}


def parts(O, H, L, C, A, per):
    """買いの部品だけ。売りは上下を裏返して同じものを呼ぶ"""
    S = pd.Series; s = lambda v, k=1: np.r_[np.full(k, np.nan), v[:-k]]; b, r = np.abs(C - O), np.maximum(H - L, 1e-9); up, dn = C > O, C < O; lw, uw = np.minimum(O, C) - L, H - np.maximum(O, C)
    O1, C1, H1, L1, b1, r1, O2, C2, b2 = s(O), s(C), s(H), s(L), s(b), s(r), s(O, 2), s(C, 2), s(b, 2); mn = lambda w: S(L).rolling(w).min().values; mx = lambda w: S(H).rolling(w).max().values
    low = L <= mn(10); big = r > .6 * A; f = {}; D1, U1 = C1 < O1, C1 > O1
    f["カラカサ (下げた後・長い下ひげ)"] = low & big & (lw >= 2 * b) & (lw >= .55 * r) & (uw <= .2 * r); f["トンカチ (下げた後・長い上ひげ)"] = (mn(3) <= mn(10)) & big & (uw >= 2 * b) & (uw >= .55 * r) & (lw <= .2 * r)
    f["トンボ (下ひげの十字)"] = big & (b <= .1 * r) & (lw >= .7 * r); f["明けの明星"] = (C2 < O2) & (b2 > .6 * A) & (b1 < .3 * A) & up & (b > .4 * A) & (C > (O2 + C2) / 2)
    f["陽の包み足"] = D1 & up & (C >= O1) & (O <= C1) & (b > b1) & (b > .3 * A); f["陽のはらみ"] = D1 & (b1 > .7 * A) & (np.maximum(O, C) < O1) & (np.minimum(O, C) > C1) & (b < .5 * b1)
    f["切り込み線"] = D1 & (b1 > .6 * A) & up & (O <= C1) & (C > (O1 + C1) / 2) & (C < O1); f["毛抜き底"] = (np.abs(L - L1) <= .05 * A) & low & D1 & up
    f["赤三兵"] = up & U1 & (C2 > O2) & (np.minimum(np.minimum(b, b1), b2) > .3 * A); f["大陽線"] = up & (b >= 1.2 * A); f["丸坊主の陽線"] = up & (b >= .8 * A) & (uw + lw <= .1 * r)
    roll = lambda x, w: S(x.astype(float)).rolling(w).sum().values == w; f["小陽線の連続"] = roll(up & (b < .5 * A), 3); f["陽線5本連続"] = roll(up, 5)
    o4, c4 = s(O, 4), s(C, 4); f["上げ三法"] = (c4 - o4 > .8 * A) & (S(H).rolling(3).max().shift().values <= s(H, 4) + .1 * A) & (S(L).rolling(3).min().shift().values >= s(L, 4)) & up & (C > c4)
    ins = (H1 < s(H, 2)) & (L1 > s(L, 2)); f["はらみの上抜け"] = ins & (C > s(H, 2)); f["両側を包む陽線"] = (H > H1) & (L < L1) & up & (C > H1)
    lo, hi = s(mn(20)), s(mx(20)); f["20本安値のだまし"] = (L < lo) & (C > lo) & up; x = C > hi; f["20本高値の抜け"] = x & ~(s(x.astype(float)) > 0); x = C > s(mx(per)); f["1日高値の抜け"] = x & ~(s(x.astype(float)) > 0)
    f["縮みの後の上抜け"] = (r1 <= s(S(r).rolling(7).min().values)) & (C > H1) & up; f["十字の後の陽線"] = (b1 <= .1 * r1) & (r1 > .5 * A) & up & (C > H1); f["全戻しの陽線"] = D1 & (b1 >= A) & (C > O1)
    c = S(C); u = c.diff(); rsi = (100 - 100 / (1 + u.clip(lower=0).ewm(alpha=1 / 14).mean() / (-u.clip(upper=0)).ewm(alpha=1 / 14).mean())).values; cr = lambda v: (v > 0) & (s(v) <= 0)
    f["RSI50上抜け"] = cr(rsi - 50); f["RSI30から戻る"] = cr(rsi - 30); m = c.ewm(span=12).mean() - c.ewm(span=26).mean(); f["MACDゴールデンクロス"] = cr((m - m.ewm(span=9).mean()).values)
    sm, sd = c.rolling(20).mean().values, c.rolling(20).std().values; f["SMA20上抜け"] = cr(C - sm); f["平均線20/75の上向き交差"] = cr(sm - c.rolling(75).mean().values); f["-2σタッチ"] = (L <= sm - 2 * sd) & ~(s(L) <= s(sm - 2 * sd)); f["+2σを終値で超える"] = cr(C - sm - 2 * sd)
    md = lambda w: (S(H).rolling(w).max() + S(L).rolling(w).min()) / 2; sa, sb = ((md(9) + md(26)) / 2).shift(26).values, md(52).shift(26).values; f["一目の雲の上抜け"] = cr(C - np.fmax(sa, sb))
    k = S((C - mn(14)) / np.maximum(mx(14) - mn(14), 1e-9)).rolling(3).mean(); k2 = k.rolling(3).mean(); f["ストキャス20から上向き"] = cr((k - k2).values) & (k.values < .25); f["平均線20への押し目"] = (sm > s(sm, 5)) & (L <= sm) & (C > sm) & up & (C1 > s(sm))
    for w in (3, 6):
        for q in CP.find(O, H, L, C, A, w): f.setdefault(CP.NAME[1][q[0]], np.zeros(len(C), bool))[q[1]] = True
    return {k: np.asarray(f.get(k, np.zeros(len(C), bool)), bool) for k in SELL}


F.forms = parts


def near(x): y = x.copy(); y[1:] |= x[:-1]; y[2:] |= x[:-2]; return y


def sig(q, a, b, way, sides, N=None):
    """2つの部品が3本以内にそろった足と向き"""
    u = []
    for k in (0, 1):
        x = q["F"][k][a] if b is None else None
        if b is not None: y = (N or NEAR)[k][a] & (N or NEAR)[k][b]; x = y.copy(); x[1:] &= ~y[:-1]
        u.append((np.flatnonzero(x & q["warm"]), k if way > 0 else 1 - k))
    u = [v for v in u if sides == "両方" or v[1] == (0 if sides == "買い" else 1)]; ix, sd = np.concatenate([v[0] for v in u]), np.concatenate([np.full(len(v[0]), v[1]) for v in u]); o = np.argsort(ix, kind="stable"); return ix[o], sd[o].astype(np.int64)


def one(a):
    seed, tf = a; res = []; cnt = 0; Q = {}; names = list(SELL)
    for p in E.PAIRS:
        d = F.base(p); d = E.fake(d, 2000 + seed) if seed else d; q = Q[p] = F.prepare(d, tf, pip=E.PAIRS[p][2]); q["N"] = [{k: near(v) for k, v in q["F"][j].items()} for j in (0, 1)]
    q = Q["USDJPY"]; nm = 100 if tf == "4h" else 200
    for x, y in [(n, None) for n in names] + list(itertools.combinations(names, 2)):
        for way in (1, -1):
            for sides in ("両方", "買い", "売り"):
                ix, sd = sig(q, x, y, way, sides, q["N"])
                if len(ix) < nm: continue
                M = np.where(sd == 0, q["M"][0][:2, ix], q["M"][1][:2, ix]); o = F.scan(ix, sd, M, q["T"][:7, ix], CT, q["R"], q["X"], q["B"], q["yr"], nm); cnt += len(o)
                for v in o:
                    v = dict(zip(F.COL, v)); m = min(v["t"], v["tx"])
                    if m < 2.5 or min(v["p1"], v["p2"], v["p3"]) <= 0 or v["yr"] < .7: continue
                    r = dict(v, x=x, y=y or "-", way=way, sides=sides, tf=tf, m=m); z = []
                    if m >= 3:
                        for p in ("EURJPY", "EURUSD"):
                            g = Q[p]; i2, s2 = sig(g, x, y, way, sides, g["N"]); c = int(v["a"]); k = g["T"][int(v["t_"]), i2] & (True if c < 0 else np.where(s2 == 0, g["M"][0][c, i2], g["M"][1][c, i2])); i2, s2 = i2[k], s2[k]; free = -1; R = []; e = int(v["e"])
                            for i, s in zip(i2, s2):
                                if i >= free and np.isfinite(g["R"][e, s, i]): R.append(g["R"][e, s, i]); free = g["X"][e, s, i]
                            r[p] = np.mean(R) if R else np.nan; r[p + "_n"] = len(R); z += R
                        r["t_eur"] = E.tt(z)
                    res.append(r)
    pickle.dump((cnt, pd.DataFrame(res)), open(f"{DIR}/{tf}_{seed}.pkl", "wb")); return seed, tf, cnt, len(res)


if __name__ == "__main__" and sys.argv[1] == "scan":
    for p in E.PAIRS: F.base(p)
    with Pool(2) as P:
        for v in P.imap_unordered(one, [(s, t) for s in range(int(sys.argv[2]) + 1) for t in ("4h", "1h", "30min", "15min", "5min")], chunksize=1): print(v, flush=True)
