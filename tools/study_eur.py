"""2027-01-01 ユーロ円・ユーロドルの研究 (利用者『過去相場を分析して、取れたであろう場所、取れなかった理由、どうしたら取れていたかを分析。取れる作戦が見つかったらシミュレーションを徹底的に』)
python tools/study_eur.py census | grid | time。結果 reports/eur_study.md。値段はユーロドルだけ100倍し、どの通貨も 1pip = 0.01 にそろえる
費用 (往復・滑り込み): ドル円 0.5・ユーロドル 0.8・ユーロ円 1.0pips。期間 〜2011 / 2012〜2019 / 2020〜。合格の線は結果を見る前に固定"""
import sys, itertools, pickle, os
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from multiprocessing import Pool
from fxpred import m1data, explore as ex, evolve, flowtiming as ft
PAIRS = {"USDJPY": ("ドル円", 1., .5), "EURUSD": ("ユーロドル", 100., .8), "EURJPY": ("ユーロ円", 1., 1.0)}
CACHE = "/tmp/eurstudy"; os.makedirs(CACHE, exist_ok=True)


def filled(p):
    """1分足の欠けた日 (ユーロドルは約3分の1の日が無い) を、残り2通貨の割り算・掛け算で埋める。2011年以降のずれの真ん中は 0.1〜0.4pips"""
    d = m1data.load(pair=p)
    if p == "USDJPY": return d
    o = m1data.load(pair="EURJPY" if p == "EURUSD" else "EURUSD"); u = m1data.load(pair="USDJPY"); k = o.index.intersection(u.index); o, u = o.loc[k], u.loc[k]
    x = pd.DataFrame({c: (o[c] / u[c] if p == "EURUSD" else o[c] * u[c]) for c in ("Open", "Close")}); x["High"], x["Low"] = x.max(axis=1), x.min(axis=1)
    n = pd.Series(1, index=d.index).groupby(d.index.floor("D")).sum(); ok = set(n.index[n >= 600]); day = x.index.floor("D")
    return pd.concat([d[d.index.floor("D").isin(ok)], x[~day.isin(ok)][["Open", "High", "Low", "Close"]]]).sort_index()


def m15(p):
    f = f"{CACHE}/{p}.pkl"
    if not os.path.exists(f):
        d = m1data.resample(filled(p), "15min")[["Open", "High", "Low", "Close"]] * PAIRS[p][1]
        k = d.index.tz_convert("America/New_York"); d = d[~((k.dayofweek == 5) | ((k.dayofweek == 4) & (k.hour >= 17)) | ((k.dayofweek == 6) & (k.hour < 17)))]
        d.to_pickle(f)
    return pd.read_pickle(f)


def fake(d, seed):
    """偽の相場: 15分足ごとに上下をでたらめに裏返す。荒さの波・時間帯の癖はそのまま、向きの癖だけが消える"""
    s = np.random.default_rng(seed).choice([-1., 1.], len(d)); c = np.log(d.Close.values); o, h, l = (np.log(d[k].values) for k in ("Open", "High", "Low"))
    pc = np.r_[o[0], c[:-1]]; r = s * (c - pc); nc = o[0] + np.cumsum(r); np_ = np.r_[o[0], nc[:-1]]
    a, b = np_ + s * (h - pc), np_ + s * (l - pc)
    return pd.DataFrame({"Open": np.exp(np_ + s * (o - pc)), "High": np.exp(np.maximum(a, b)), "Low": np.exp(np.minimum(a, b)), "Close": np.exp(nc)}, index=d.index)


def tt(v):
    v = np.asarray(v, float); return v.mean() / v.std() * len(v) ** .5 if len(v) > 5 and v.std() > 0 else 0.


# ---------------------------------------------------------------- 1. 取れたはずの場所と、取れなかった理由
def zigzag(H, L, T):
    """後から見た波。T 以上戻ったら折り返し。戻り値 [(始まり, 終わり, 向き)]"""
    out, d, hi, lo, ih, il, st = [], 0, H[0], L[0], 0, 0, 0
    for i in range(1, len(H)):
        if not T[i] > 0: hi, lo, ih, il, st = H[i], L[i], i, i, i; continue
        if d >= 0 and H[i] > hi: hi, ih = H[i], i
        if d <= 0 and L[i] < lo: lo, il = L[i], i
        if d >= 0 and hi - L[i] >= T[i]:
            if d == 1: out.append((st, ih, 1))
            d, st, lo, il = -1, ih, L[i], i
        elif d <= 0 and H[i] - lo >= T[i]:
            if d == -1: out.append((st, il, -1))
            d, st, hi, ih = 1, il, H[i], i
    return out


def census(p):
    nm, _, cost = PAIRS[p]; d = evolve.prepare(m15(p)); O, H, L, C, A = (d[k].values.astype(float) for k in ("Open", "High", "Low", "Close", "atr"))
    day = d.index.floor("D"); g = pd.DataFrame({"h": H, "l": L}, index=day).groupby(level=0).agg({"h": "max", "l": "min"}); g = g[g.index.dayofweek < 5]
    adr = (g.h - g.l).rolling(20).mean().shift().reindex(day, method="ffill").values
    Z = [z for z in zigzag(H, L, adr * .7) if abs((H if z[2] > 0 else L)[z[1]] - (L if z[2] > 0 else H)[z[0]]) >= adr[z[1]]]
    hr = d.jst_h.values; al = (hr >= 10) | (hr < 1)
    sig, tr, T = [], [], []
    for k, b in evolve.BENCH.items():
        s = ft.trendline_signal(d, w=3, maxd=30, big=b["big"], mid=b["mid"]).astype(np.int64); s[:2500] = 0
        sig.append(s); tr.append(ft.trend(d, b["big"], b["mid"]))
        e, x, sd, R = ex.run(O, H, L, C, np.maximum(A, .05), s, al, 1., 0., 4., 2., 96, cost / 100, False)
        T.append(pd.DataFrame({"e": e, "x": x, "s": sd.astype(int), "R": R, "pips": R * np.maximum(A, .05)[e] * 100}))
    T = pd.concat(T).reset_index(drop=True); inS = np.zeros(len(T), bool); rows = []
    for a, b, s in Z:
        if a < 2500: continue
        size = abs((H if s > 0 else L)[b] - (L if s > 0 else H)[a]) * 100
        k = (T.s == s) & (T.e >= a) & (T.e < b); inS |= k.values; t = T[k]
        any_ = [np.flatnonzero(x[a:b] == s) for x in sig]; n_all = sum(map(len, any_)); n_in = sum(al[a + x].sum() for x in any_)
        ali = max((x[a:max(b, a + 1)] == s).mean() for x in tr)
        if len(t):
            net = t.pips.sum(); first = (C[t.e.min()] - (L if s > 0 else H)[a]) * s * 100 / size
            why = "取れた" if net > .2 * size else "少しだけ取れた" if net > 0 else "入ったが損切りで終わった"
        else:
            net = first = np.nan
            why = "流れの判定がほとんどそろわなかった" if n_all == 0 and ali < .25 else "流れは合ったが、入る形が出なかった" if n_all == 0 else "合図は出たが、夜中〜朝10時だった" if n_in == 0 else "合図は出たが、別の取引を持っていた"
        rows.append((d.index[a], size, size / adr[b] / 100, b - a, why, net, first, ali, len(t)))
    z = pd.DataFrame(rows, columns=["t", "size", "adr", "bars", "why", "net", "first", "ali", "n"]); yrs = (d.index[-1] - d.index[2500]).days / 365.25
    L_ = [f"\n### {nm}", f"1日の値幅以上に伸びた波: 23年で {len(z)}回・年 {len(z) / yrs:.0f}回・大きさの真ん中 {z['size'].median():.0f}pips・かかった時間の真ん中 {z.bars.median() / 4:.0f}時間", "", "| 結果 | 割合 | 波の大きさの真ん中 | 取れた分 (波の何割) |", "|---|---|---|---|"]
    for w, v in z.groupby("why"): L_.append(f"| {w} | {len(v) / len(z):.0%} | {v['size'].median():.0f}pips | {(v.net.sum() / v['size'].sum()):+.0%} |" if v.net.notna().any() else f"| {w} | {len(v) / len(z):.0%} | {v['size'].median():.0f}pips | - |")
    f = z["first"].dropna(); L_.append(f"\n入れた波では、最初に入った時点で波の {f.median():.0%} がもう終わっていた")
    i, o = T[inS], T[~inS]
    L_.append(f"波の中の取引 {len(i)}回 平均 {i.R.mean():+.2f}R・波の外の取引 (だまし) {len(o)}回 平均 {o.R.mean():+.2f}R・だましの割合 {len(o) / len(T):.0%}・合わせて 1回 {T.R.mean():+.3f}R")
    c = pd.Series(np.log(C)); r1 = c.diff(); vr = [(n, c.diff(n).var() / (n * r1.var())) for n in (4, 16, 96, 288, 960)]
    L_.append("動きの続きやすさ (1より上 = 続く・下 = 戻る): " + " / ".join(f"{n / 4:g}時間 {v:.2f}" for n, v in vr))
    y = d.index[T.e].year; L_.append("年代ごとの1回: " + " / ".join(f"{n} {T.R[(y >= a) & (y < b)].mean():+.3f}R" for n, a, b in (("〜2011", 0, 2012), ("2012-19", 2012, 2020), ("2020-", 2020, 2100))))
    return "\n".join(L_)


# ---------------------------------------------------------------- 2. どうしたら取れたか: 入り方 × 足 × 流れ × 決済 × 時間
EXITS = {"損1・2Rで建値・追4": (1, 0, 4, 2, 1), "損2・追3": (2, 0, 3, 0, 1), "損2・追6": (2, 0, 6, 0, 2), "損1・利1": (1, 1, 0, 0, 1), "損1・利3": (1, 3, 0, 0, 2), "損2・利2": (2, 2, 0, 0, 1), "損3・時間だけ": (3, 0, 0, 0, .5), "損1.5・利0.75": (1.5, .75, 0, 0, .5)}
FILT = ("なし", "20日の流れと同じ", "20日の流れと逆", "勢い強い", "勢い弱い")
HOURS = ("10-25時", "8-28時")


def entries(d, per):
    c, H, L = d.Close, d.High, d.Low; out = {}
    cr = lambda x: np.where((x > 0) & (x.shift() <= 0), 1, np.where((x < 0) & (x.shift() >= 0), -1, 0))
    for n in (20, 55, 120):
        hi, lo = H.rolling(n).max().shift(), L.rolling(n).min().shift(); u, v = c > hi, c < lo
        out[f"{n}本の高安を抜けた向き"] = np.where(u & ~u.shift(fill_value=False), 1, np.where(v & ~v.shift(fill_value=False), -1, 0))
    for a, b in ((10, 50), (20, 100)): out[f"平均線 {a}/{b} の交差"] = cr(c.ewm(span=a).mean() - c.ewm(span=b).mean())
    out["MACDの0越え"] = cr(d.mh)
    z = (c - d.mid20) / d.sd20
    out["2σから戻る (逆張り)"] = np.where((z > -2) & (z.shift() <= -2), 1, np.where((z < 2) & (z.shift() >= 2), -1, 0))
    out["2.5σで逆張り"] = np.where((z <= -2.5) & (z.shift() > -2.5), 1, np.where((z >= 2.5) & (z.shift() < 2.5), -1, 0))
    out["RSI 25/75 から戻る (逆張り)"] = np.where((d.rsi > 25) & (d.rsi.shift() <= 25), 1, np.where((d.rsi < 75) & (d.rsi.shift() >= 75), -1, 0))
    sh = d.ret1_z
    for k in (3.5, 5.): out[f"急な動き{k:g}σに付く"] = np.where(sh >= k, 1, np.where(sh <= -k, -1, 0))
    out["急な動き3.5σに逆らう"] = -out["急な動き3.5σに付く"]
    s = ft.trendline_signal(d, w=3, maxd=30, big=3 * per / 96, mid=.5 * per / 96); out["転換ライン (A部の形)"] = s
    return {k: np.asarray(v).astype(np.int64) for k, v in out.items()}


def grid(a):
    """1つの相場で全部の組み合わせ。戻り値: 名前 → (入った時刻, R)"""
    p, seed = a; raw = m15(p); raw = fake(raw, seed) if seed else raw; cost = PAIRS[p][2] / 100; res = []
    for tf, per in (("15min", 96), ("1h", 24), ("4h", 6)):
        d = ex.bars(tf=None, src=raw.copy() if tf == "15min" else raw.resample(tf).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()); d = d[d.atr > 0]
        O, H, L, C, A = (d[k].values.astype(float) for k in ("Open", "High", "Low", "Close", "atr")); A = np.maximum(A, .05)
        e20 = d.Close.ewm(span=20 * per).mean(); up = np.sign(e20.diff(per)).fillna(0).values.astype(int)
        h = ((d.index + pd.Timedelta(tf)).tz_convert("Asia/Tokyo")).hour.values; AL = {"10-25時": (h >= 10) | (h < 1), "8-28時": (h >= 8) | (h < 4)}
        st = d.adx.values >= 25; yr = d.index.year.values
        for en, s0 in entries(d, per).items():
            s0 = s0.copy(); s0[:25 * per] = 0
            for fl in FILT:
                s = s0 if fl == "なし" else np.where({"20日の流れと同じ": s0 == up, "20日の流れと逆": s0 == -up, "勢い強い": st, "勢い弱い": ~st}[fl], s0, 0)
                for xn, (sl, tp, trail, be, hd) in EXITS.items():
                    for hn in HOURS:
                        e, x, sd, R = ex.run(O, H, L, C, A, s, AL[hn], sl, tp, trail, be, max(int(hd * per), 3), cost, False)
                        if len(R) < 150: continue
                        y = yr[e]; pr = [R[y < 2012], R[(y >= 2012) & (y < 2020)], R[y >= 2020]]
                        if min(map(len, pr)) < 30: continue
                        g = pd.Series(R).groupby(y); ys = g.sum()
                        res.append(dict(key=f"{tf}|{en}|{fl}|{xn}|{hn}", n=len(R), R=R.mean(), t=tt(R), win=(R > 0).mean(), p1=pr[0].mean(), p2=pr[1].mean(), p3=pr[2].mean(), pos=(ys > 0).mean(),
                                        trim=np.sort(R)[:int(len(R) * .95)].mean(), ys=ys.to_dict() if not seed else None, yn=g.size().to_dict() if not seed else None, yq=g.apply(lambda v: (v ** 2).sum()).to_dict() if not seed else None))
    r = pd.DataFrame(res); r.to_pickle(f"{CACHE}/grid_{p}_{seed}.pkl"); return p, seed, len(r), r.t.max(), int(good(r).sum())


def good(r): return (r[["p1", "p2", "p3"]].min(axis=1) > 0) & (r.pos >= .7) & (r.trim > -.9) & (r.t > 2)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "census":
        with Pool(2) as P: print("\n".join(P.map(census, PAIRS)))
    if cmd == "grid":
        N = int(sys.argv[2])
        for p in PAIRS: m15(p)
        with Pool(2) as P:
            for r in P.imap_unordered(grid, [(p, s) for s in range(N + 1) for p in PAIRS], chunksize=1): print(r, flush=True)
