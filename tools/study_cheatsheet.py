"""2027-01-01 利用者が送った『買え/売れ 信頼度★』の表 24通りを、ドル円 2004〜2023年で確かめる (2024年からは封印)。結果 reports/cheatsheet_study.md
形の決め方・決済・線は結果を見る前に固定。A = 直近14本の平均の値幅。2つの条件は、3本以内にそろった足の確定で成立 → 次の足の始値で入る
決済2つ: 五分 = 損切り・利確とも 1.5A・24本まで (でたらめなら勝率は約50%) / 伸ばす = 損1A・2Aで建値・4Aで追う・96本。費用 0.5pips"""
import sys; sys.path[:0] = [".", "tools"]
import numpy as np, pandas as pd
from fxpred import explore as ex, lab_tests as lt
import study_eur as E
raw = lt.open_part(E.m15("USDJPY")); N = 3


def near(x, n=N): return pd.Series(x).rolling(n, min_periods=1).max().values > 0
def both(a, b):
    k = near(a) & near(b); return k & ~np.r_[False, k[:-1]]


def side_forms(O, H, L, C, A):
    """買いの形だけを書く。売りは上下を裏返した足で同じものを呼ぶ"""
    s = lambda v, k: np.r_[np.full(k, np.nan), v[:-k]]
    b, r = np.abs(C - O), np.maximum(H - L, 1e-9); up, dn = C > O, C < O; lw, uw = np.minimum(O, C) - L, H - np.maximum(O, C); f = {}
    O1, C1, O2, C2, b1, b2 = s(O, 1), s(C, 1), s(O, 2), s(C, 2), s(b, 1), s(b, 2)
    f["明星"] = (C2 < O2) & (b2 > .6 * A) & (b1 < .3 * A) & up & (b > .4 * A) & (C > (O2 + C2) / 2)
    f["包み"] = (C1 < O1) & up & (C >= O1) & (O <= C1) & (b > b1) & (b > .3 * A)
    f["ピン"] = (lw >= .6 * r) & (lw >= 2 * b) & (uw <= .2 * r) & (r > .5 * A)
    f["カラカサ"] = (lw >= .5 * r) & (lw >= 1.5 * b) & (b >= .15 * r) & (uw <= .1 * r) & (r > .5 * A)
    f["三兵"] = up & (C1 > O1) & (C2 > O2) & (np.minimum(np.minimum(b, b1), b2) > .3 * A) & (C > C1) & (C1 > C2)
    sm = up & (b > .05 * A) & (b < .5 * A); f["小さい足"] = sm; f["小さい足の連続"] = sm & near(s(sm.astype(float), 1), 1) & near(s(sm.astype(float), 2), 1)
    f["同じ色の連続"] = up & (C1 > O1) & (C2 > O2); f["大きい足"] = up & (b >= 1. * A)
    lo20 = pd.Series(L).rolling(20).min().shift().values; f["だまし"] = (L < lo20) & (C > lo20) & up; f["長いひげ"] = up & (lw >= .5 * r) & (r > .5 * A)
    # 山と谷 (前後3本より高い・低い。3本後に確定してから使う)
    n, w = len(C), 3; mx = pd.Series(H).rolling(2 * w + 1, center=True).max().values; mn = pd.Series(L).rolling(2 * w + 1, center=True).min().values
    g = {k: np.zeros(n, bool) for k in ("ダブル", "三尊", "フラッグ", "ペナント")}; P, Q, used = [], [], {k: -1 for k in g}
    for i in range(40, n):
        j = i - w
        if H[j] == mx[j]: P.append((j, H[j]))
        if L[j] == mn[j]: Q.append((j, L[j]))
        if len(P) < 3 or len(Q) < 3: continue
        a = A[i]; (q1, l1), (q2, l2), (q3, l3) = Q[-3:]
        top = [p for p in P[-6:] if q2 < p[0] < q3]
        if top and i - q3 <= 30 and abs(l2 - l3) <= .5 * a and used["ダブル"] != q3:
            nk = max(p[1] for p in top)
            if nk - max(l2, l3) >= 1.5 * a and C[i] > nk: g["ダブル"][i] = True; used["ダブル"] = q3
        t1 = [p for p in P[-8:] if q1 < p[0] < q2]
        if top and t1 and i - q3 <= 30 and l2 < min(l1, l3) - .5 * a and abs(l1 - l3) <= 1. * a and used["三尊"] != q3:
            k1, k2 = max(t1, key=lambda v: v[1]), max(top, key=lambda v: v[1]); nk = k2[1] + (k2[1] - k1[1]) / (k2[0] - k1[0]) * (i - k2[0])
            if C[i] > nk: g["三尊"][i] = True; used["三尊"] = q3
        (p1, h1), (p2, h2) = P[-2:]
        if h2 < h1 and i - p1 <= 40 and p2 > p1 and h1 - L[max(0, p1 - 12):p1 + 1].min() >= 3 * a:       # 旗ざお: 12本以内に 3A 以上の上げ
            ql = [v for v in Q[-5:] if v[0] > p1]; line = h2 + (h2 - h1) / (p2 - p1) * (i - p2)
            if len(ql) >= 2 and C[i] > line and C[i - 1] <= line + (h1 - h2) / (p2 - p1):
                k = "フラッグ" if ql[-1][1] < ql[-2][1] else "ペナント"
                if used[k] != p2: g[k][i] = True; used[k] = p2
    return {**f, **g}


ROWS = [  # (名前, 向き, ★, 条件1, 条件2)  時間は (始, 終) 日本時間
    ("明けの明星+ピンバー", 1, 3, "明星", "ピン"), ("陽線の包み足+小陽線連続", 1, 2, "包み", "小さい足の連続"), ("赤三兵+カラカサ", 1, 1, "三兵", "カラカサ"),
    ("宵の明星+トンカチ", -1, 3, "明星", "ピン"), ("陰線の包み足+連続陰線", -1, 2, "包み", "同じ色の連続"), ("黒三兵+小陰線", -1, 1, "三兵", "小さい足"),
    ("上昇フラッグ+RSI50上抜け", 1, 3, "フラッグ", "RSI50"), ("逆三尊+MACDゴールデンクロス", 1, 2, "三尊", "MACD"), ("上昇ペナント+SMA20上抜け", 1, 1, "ペナント", "SMA20"),
    ("下降ペナント+MACDデッドクロス", -1, 3, "ペナント", "MACD"), ("ダブルトップ+2σタッチ", -1, 2, "ダブル", "2σ"), ("三尊+RSI50割れ", -1, 1, "三尊", "RSI50"),
    ("NY前半+大陽線", 1, 3, (22, 25), "大きい足"), ("ロンドン前半+陽線の包み足", 1, 2, (17, 22), "包み"), ("東京前半+小陽線の連続", 1, 1, (9, 14), "小さい足の連続"),
    ("NY後半+大陰線", -1, 3, (26, 30), "大きい足"), ("ロンドン後半+フェイクブレイク陰線", -1, 2, (22, 27), "だまし"), ("東京後半+上ヒゲ陰線", -1, 1, (14, 19), "長いひげ"),
    ("ダブルボトム+陽線の包み足", 1, 3, "ダブル", "包み"), ("逆三尊+ピンバー", 1, 2, "三尊", "ピン"), ("上昇ペナント+大陽線", 1, 1, "ペナント", "大きい足"),
    ("ダブルトップ+陰線の包み足", -1, 3, "ダブル", "包み"), ("三尊+ピンバー", -1, 2, "三尊", "ピン"), ("下降フラッグ+大陰線", -1, 1, "フラッグ", "大きい足")]
EX = {"五分": (1.5, 1.5, 0, 0, 24), "伸ばす": (1, 0, 4, 2, 96)}
tt = E.tt; res = []; rng = np.random.default_rng(0)
for tf in ("15min", "1h", "4h"):
    d = raw if tf == "15min" else raw.resample(tf).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    O, H, L, C = (d[k].values.astype(float) for k in ("Open", "High", "Low", "Close")); pc = np.r_[O[0], C[:-1]]
    A = np.maximum(pd.Series(np.maximum(H, pc) - np.minimum(L, pc)).rolling(14, min_periods=1).mean().values, .03); c = pd.Series(C)
    F = {1: side_forms(O, H, L, C, A), -1: side_forms(-O, -L, -H, -C, A)}
    u = c.diff(); rsi = (100 - 100 / (1 + u.clip(lower=0).ewm(alpha=1 / 14).mean() / (-u.clip(upper=0)).ewm(alpha=1 / 14).mean())).values - 50
    m = c.ewm(span=12).mean() - c.ewm(span=26).mean(); mh = (m - m.ewm(span=9).mean()).values; sma = c.rolling(20).mean().values; sd = c.rolling(20).std().values
    for s in (1, -1):
        cr = lambda v: (s * v > 0) & (s * np.r_[np.nan, v[:-1]] <= 0)
        F[s]["RSI50"], F[s]["MACD"], F[s]["SMA20"] = cr(rsi), cr(mh), cr(C - sma); F[s]["2σ"] = near((H >= sma + 2 * sd) if s < 0 else (L <= sma - 2 * sd), 20)
    h = (d.index + pd.Timedelta(tf)).tz_convert("Asia/Tokyo").hour.values; yr = d.index.year.values; al = np.ones(len(C), bool); al[:200] = False
    for nm, s, star, a, b in ROWS:
        x = (np.isin(h, [q % 24 for q in range(*a)]) & F[s][b]) if isinstance(a, tuple) else both(F[s][a], F[s][b])
        for en, (sl, tp, tr, be, hd) in EX.items():
            run = lambda k: ex.run(O, H, L, C, A, (k * s).astype(np.int64), al, sl, tp, tr, be, hd, .005, False)
            e, _, _, R = run(x); n = len(R)
            if n < 30: res.append(dict(tf=tf, nm=nm, star=star, ex=en, n=n)); continue
            # 同じ時刻・同じ数・同じ向きで適当に入る
            hc = pd.Series(h[x & al]).value_counts(); rb = []
            for _ in range(20):
                k = np.zeros(len(C), bool)
                for hh, q in hc.items(): k[rng.choice(np.flatnonzero((h == hh) & al), q, replace=False)] = True
                v = run(k)[3]; rb.append((v.mean(), (v > 0).mean()))
            rb = np.array(rb).mean(0); y = yr[e]; p = [R[(y >= i) & (y < j)].mean() if ((y >= i) & (y < j)).any() else np.nan for i, j in ((0, 2011), (2011, 2017), (2017, 2024))]
            res.append(dict(tf=tf, nm=nm, star=star, ex=en, n=n, R=R.mean(), win=(R > 0).mean(), t=tt(R), rR=rb[0], rw=rb[1], p1=p[0], p2=p[1], p3=p[2], tot=R.sum()))
r = pd.DataFrame(res); r.to_pickle("/tmp/cheat.pkl"); g = r.dropna(subset=["R"]); pd.set_option("display.width", 250)
M = len(g); line = float(np.quantile([rng.normal(size=M).max() for _ in range(4000)], .95))
L_ = [f"試した数 {len(r)} (うち30回以上 {M})・偶然でも出る一番良い t の95%点 {line:.2f}", ""]
L_.append("| ★ | 足 | 形 | 回数 | 勝率 (五分) | 適当な入り | 1回 (五分) | 1回 (伸ばす) | t (五分/伸ばす) |\n|---|---|---|---|---|---|---|---|---|")
for (tf, nm), v in r.groupby(["tf", "nm"], sort=False):
    a, b = v[v.ex == "五分"].iloc[0], v[v.ex == "伸ばす"].iloc[0]
    L_.append(f"| {a.star} | {tf} | {nm} | {a.n} | " + (f"{a.win:.1%} | {a.rw:.1%} | {a.R:+.3f}R | " if a.n >= 30 else "回数不足 | - | - | ") + (f"{b.R:+.3f}R | {a.t:.1f} / {b.t:.1f} |" if a.n >= 30 and b.n >= 30 else "- | - |"))
L_.append("\n★の数ごと (全部の取引をまとめて):")
for (en, st), v in g.groupby(["ex", "star"]): L_.append(f"- {en} ★{st}: {int(v.n.sum())}回・勝率 {np.average(v.win, weights=v.n):.1%} (適当 {np.average(v.rw, weights=v.n):.1%})・1回 {v.tot.sum() / v.n.sum():+.3f}R (適当 {np.average(v.rR, weights=v.n):+.3f}R)")
ok = g[(g[["p1", "p2", "p3"]].min(axis=1) > 0) & (g.R > g.rR)]; L_.append("\n3期間ともプラスで、適当な入りより良いもの (t の順。合格は線より上だけ):")
for v in ok.sort_values("t", ascending=False).itertuples(): L_.append(f"- {v.tf} {v.nm} ★{v.star} {v.ex}: {v.n}回 {v.R:+.3f}R 勝率{v.win:.0%} t {v.t:.2f} ({v.p1:+.2f}/{v.p2:+.2f}/{v.p3:+.2f}) {'合格' if v.t > line else '届かない'}")
L_.append(f"\nプラスの割合 {(g.R > 0).mean():.0%}・合格 {(ok.t > line).sum()}個"); print("\n".join(L_)); open("/tmp/cheat.md", "w").write("\n".join(L_))
