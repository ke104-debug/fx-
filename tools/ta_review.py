"""テクニカルの使い方の見直し (2026-12-13 利用者『テクニカル分析をうまく使えているか、ちゃんと考えておいて。様々なテクニカルの調査と使い方も』)。

研究だけ。通知・売買の決まり・本番の設定は変えない。結果は reports/ta_review.md。
偶然の対策として、確かめる案は先に下の PLAN に書いた数 (13個) だけにして、作る (2004-2015)・確かめる (2016-) の両期間と、
『同じ年・同じ時間帯に適当に入った場合』との差、日ごとにまとめた t 値 (同じ日の取引は独立でないため) を出す。

使い方: python tools/ta_review.py   (data/m1 に data-m1 ブランチの1分足が必要)
"""
import os
import sys
import time

import numpy as np
import pandas as pd

import types  # noqa: E402
sys.modules.setdefault("yfinance", types.ModuleType("yfinance"))   # 研究では値段を取りに行かない (strategies の import のため)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fxpred import m1data, zoo, flowtiming as ft  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "reports", "ta_review.md")
MAIN = dict(sl=1.0, be=2.0, trail=4.0)            # 本番 (組織A〜D) と同じ決済: 損1・2Rで建値・追4
RNG = np.random.default_rng(20261213)

PLAN = [  # 先に決めた確かめる案 (この数で偶然の幅を考える)
    "B1a 分散比 (4時間/15分) が1より大きい時だけ 組織Aの転換ライン",
    "B1b 分散比が1より小さい時だけ 2σ逆張り",
    "B2a 日足ドンチャン20日抜け (10日の逆の抜けで手じまい)",
    "B2b 日足ドンチャン55日抜け (20日の逆の抜けで手じまい)",
    "B3a 東京の時間 (9-15時) にドルを買う",
    "B3b NY の時間 (22-翌4時) にドルを売る",
    "B4a 大台00 に近づいた時の跳ね返り (00 と 37 などの普通の値の比較)",
    "B4b 大台00 を抜けた後の伸び (同じ比較)",
    "B5a 組織Aの損切り幅を『同じ時間帯の値動き』で決める",
    "B5b 組織Cの損切り幅を『同じ時間帯の値動き』で決める",
    "B6 スーパートレンドの向き替わり (流れ3日+半日)",
    "B7a 時系列モメンタム 20日 (毎日持ち替え・値動きで割る)",
    "B7b 時系列モメンタム 60日",
]


# ------------------------------------------------------------------ 道具
def ophours(d):
    jh = d.jst_h.values
    return (jh >= 10) | (jh < 1)


def tstat_day(t: pd.DataFrame) -> float:
    """同じ日の取引をまとめた t 値 (日ごとの合計の平均 / ばらつき)"""
    if len(t) < 30:
        return np.nan
    s = t.groupby(t.entry.dt.floor("D")).R.sum()
    allday = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="D"), fill_value=0.0)
    return float(allday.mean() / allday.std(ddof=1) * np.sqrt(len(allday)))


def stats(t: pd.DataFrame) -> dict:
    if not len(t):
        return {"n": 0}
    y = t.entry.dt.year
    b, c = t[y <= 2015], t[y >= 2016]
    f = lambda x: round(float(x.R.mean()), 3) if len(x) else np.nan
    w = lambda x: round(float((x.R > 0.05).mean()), 2) if len(x) else np.nan
    yrs = t.groupby(y).R.mean()
    return {"n": len(t), "n_year": round(len(t) / max(y.nunique(), 1), 1), "R": f(t), "build": f(b), "check": f(c),
            "win_b": w(b), "win_c": w(c), "t_b": round(tstat_day(b), 2), "t_c": round(tstat_day(c), 2),
            "plus_years": f"{int((yrs > 0).sum())}/{len(yrs)}"}


def random_like(d, sig, reps=3):
    """同じ年・同じ日本時間の時刻の中で、合図の足だけを入れ替える (向きはそのまま)。適当に入った場合の平均 R を作る/確かめで"""
    s = np.asarray(sig)
    idx = np.flatnonzero(s)
    key = d.index.year.values * 100 + d.jst_h.values
    pools = pd.Series(np.arange(len(d))).groupby(key).apply(np.array).to_dict()
    out = []
    for _ in range(reps):
        r = np.zeros(len(d), int)
        for i in idx:
            p = pools[key[i]]
            r[p[RNG.integers(len(p))]] = s[i]
        out.append(zoo.trades(d, r, MAIN))
    t = pd.concat(out)
    y = t.entry.dt.year
    return round(float(t.R[y <= 2015].mean()), 3), round(float(t.R[y >= 2016].mean()), 3)


def row(name, d, sig, ex=MAIN, rand=True):
    t = zoo.trades(d, sig, ex)
    st = stats(t)
    st["name"] = name
    if rand and st["n"]:
        st["rand_b"], st["rand_c"] = random_like(d, sig)
        st["edge_b"] = round(st["build"] - st["rand_b"], 3)
        st["edge_c"] = round(st["check"] - st["rand_c"], 3)
    return st, t


def macd_hist(c):
    m = c.ewm(span=12).mean() - c.ewm(span=26).mean()
    return m - m.ewm(span=9).mean()


# ------------------------------------------------------------------ A: 今の使い方の点検
def part_a(d15, fams):
    """A1: 39種のテクニカルの成績から『適当に入った場合』を引くと、作る→確かめるの差はどれだけ残るか"""
    rows = []
    op = ophours(d15)
    for nm, s in fams:
        s = np.where(op, s, 0)
        if (s != 0).sum() < 200:
            continue
        st, _ = row(nm, d15, s)
        rows.append(st)
        print(f"  A1 {nm} {st['build']:+.3f}/{st['check']:+.3f} 適当 {st.get('rand_b')}/{st.get('rand_c')}", flush=True)
    return pd.DataFrame(rows)


def part_a2(d15):
    """A2: テクニカルは『向き』と『値動きの大きさ』のどちらを当てるか (次の4時間)。順位相関"""
    c, h, l = d15.Close, d15.High, d15.Low
    fwd = c.shift(-16) / c - 1                                   # 4時間後の向き
    rng = (h.rolling(16).max().shift(-16) - l.rolling(16).min().shift(-16)) / c   # 次の4時間の値幅
    feats = {}
    feats["ATR(14) / 1日前の ATR"] = d15.atr / d15.atr.shift(96)
    m20, sd = c.rolling(20).mean(), c.rolling(20).std()
    feats["ボリンジャーの幅"] = 4 * sd / m20
    feats["直近4時間の値幅"] = (h.rolling(16).max() - l.rolling(16).min()) / c
    tod = rng.groupby([d15.index.year, d15.jst_h]).transform("mean")
    feats["同じ時間帯の過去の値幅 (時刻)"] = tod.shift(96 * 5)  # 5日前までの同じ年の平均 (近い過去だけ)
    dl = c.diff(); up_, dn_ = dl.clip(lower=0).ewm(alpha=1 / 14).mean(), (-dl.clip(upper=0)).ewm(alpha=1 / 14).mean()
    feats["RSI(14)"] = 100 - 100 / (1 + up_ / dn_)
    feats["MACD ヒストグラム"] = macd_hist(c)
    feats["20本平均との離れ"] = (c - m20) / sd
    feats["3日の流れの傾き"] = c.ewm(span=288).mean().diff(14)
    out = []
    for nm, f in feats.items():
        x = pd.DataFrame({"f": f, "fwd": fwd, "rng": rng}).dropna()
        x = x[x.index.year >= 2005]
        cs = lambda a, b: round(float(a.rank().corr(b.rank())), 3)
        b, cc = x[x.index.year <= 2015], x[x.index.year >= 2016]
        out.append({"テクニカル": nm, "向き 作る": cs(b.f, b.fwd), "向き 確かめ": cs(cc.f, cc.fwd),
                    "値幅 作る": cs(b.f, b.rng), "値幅 確かめ": cs(cc.f, cc.rng)})
    return pd.DataFrame(out)


def part_a3(t: pd.DataFrame) -> dict:
    """A3: 1回ずつ独立とみた t 値と、日ごとにまとめた t 値"""
    naive = float(t.R.mean() / t.R.std(ddof=1) * np.sqrt(len(t)))
    return {"naive": round(naive, 2), "day": round(tstat_day(t), 2)}


# ------------------------------------------------------------------ B: 新しいテクニカル・使い方
def variance_ratio(c, q=16, win=96 * 5):
    r1 = np.log(c).diff()
    rq = np.log(c).diff(q)
    return (rq.rolling(win).var() / (q * r1.rolling(win).var())).shift(1)


def donchian_daily(dd, n_in, n_out, cost=0.003):
    """日足ドンチャン: n_in 日の高値を終値で抜けたら次の日の始値で買い、n_out 日の安値を割るか損切り2ATRで手じまう"""
    O, H, L, C, A = (dd[k].values for k in ("Open", "High", "Low", "Close", "atr"))
    hh, ll = dd.High.rolling(n_in).max().shift(1).values, dd.Low.rolling(n_in).min().shift(1).values
    xh, xl = dd.High.rolling(n_out).max().shift(1).values, dd.Low.rolling(n_out).min().shift(1).values
    rows, i, n = [], 0, len(dd)
    while i < n - 2:
        s = 1 if C[i] > hh[i] else (-1 if C[i] < ll[i] else 0)
        if s == 0 or not A[i] > 0:
            i += 1; continue
        e, a = O[i + 1], A[i]; stop = e - s * 2 * a; j = i + 1; px = np.nan
        while j < n - 1:
            if (s == 1 and L[j] <= stop) or (s == -1 and H[j] >= stop):
                px = stop if (s == 1 and O[j] >= stop) or (s == -1 and O[j] <= stop) else O[j]; break
            if (s == 1 and C[j] < xl[j]) or (s == -1 and C[j] > xh[j]):
                px = O[j + 1]; j += 1; break
            j += 1
        if np.isnan(px):
            px = C[j]
        rows.append((dd.index[i + 1], dd.index[j], (s * (px - e) - cost) / (2 * a)))
        i = j
    return pd.DataFrame(rows, columns=["entry", "exit", "R"])


def session_trades(d15, h_from, h_to, side, cost=0.003):
    """毎日 日本時間 h_from 時の始値で入り h_to 時の始値で出る (h_to < h_from なら翌日)。R は直近20日の1日の値幅の 1/4 に対する割合"""
    jd = d15.index + pd.Timedelta(hours=9)
    o = pd.Series(d15.Open.values, index=jd)
    day = jd.normalize()
    a = o[(jd.hour == h_from) & (jd.minute == 0)]
    b = o[(jd.hour == h_to) & (jd.minute == 0)]
    a.index = a.index.normalize()
    b.index = b.index.normalize() - (pd.Timedelta(days=1) if h_to < h_from else pd.Timedelta(0))
    a, b = a[~a.index.duplicated()], b[~b.index.duplicated()]
    hl = pd.DataFrame({"h": d15.High.values, "l": d15.Low.values}, index=day).groupby(level=0).agg({"h": "max", "l": "min"})
    rng = (hl.h - hl.l).rolling(20).mean().shift(1)
    x = pd.concat([a.rename("a"), b.rename("b"), rng.rename("r")], axis=1).dropna()
    x = x[x.index.weekday < 5]
    x.index = x.index.tz_convert("UTC") if x.index.tz is not None else x.index.tz_localize("UTC")
    t = pd.DataFrame({"entry": x.index - pd.Timedelta(hours=9) + pd.Timedelta(hours=h_from),
                      "R": ((side * (x.b - x.a) - cost) / (0.25 * x.r)).values, "pips": (side * (x.b - x.a) * 100).values})
    return t[t.R.abs() < 50].reset_index(drop=True)


def round_level_test(m1, level_mod, placebo_mod, near=0.05, horizon=60, years=None):
    """5分足で、値が level (例: 00) から near 以内に下から近づいた時、horizon 分のうちに level を
    上に抜けた割合 (抜け) と、抜けずに near 戻った割合 (跳ね返り)。placebo は普通の値 (例: .37)"""
    d5 = m1data.resample(m1, "5min")
    c, h, l = d5.Close.values, d5.High.values, d5.Low.values
    k = horizon // 5
    out = {}
    for tag, mod in (("大台", level_mod), ("普通の値", placebo_mod)):
        lv = np.floor(c - mod) + mod + 1.0             # 上にある一番近い該当の値 (円の小数 mod)
        lv = np.where(lv - c > 1.0, lv - 1.0, lv)
        dist = lv - c
        hit = (dist > 0) & (dist <= near)
        idx = np.flatnonzero(hit[:-k])
        idx = idx[np.r_[True, np.diff(idx) > k]]        # 同じ接近を何度も数えない
        brk = bounce = 0
        cont = []
        for i in idx:
            L_ = lv[i]
            hh = h[i + 1:i + 1 + k]; ll = l[i + 1:i + 1 + k]
            j_b = np.flatnonzero(hh >= L_ + 0.02)        # 2銭抜けた
            j_r = np.flatnonzero(ll <= L_ - near * 2)    # 跳ね返り
            if len(j_b) and (not len(j_r) or j_b[0] < j_r[0]):
                brk += 1
                j = i + 1 + j_b[0]
                if j + 6 < len(c):
                    cont.append((c[j + 6] - L_) * 100)   # 抜けてから30分後の位置 (pips)
            elif len(j_r):
                bounce += 1
        n = len(idx)
        out[tag] = {"近づいた回数": n, "抜けた割合": round(brk / n, 3), "跳ね返った割合": round(bounce / n, 3),
                    "抜けた後30分の伸び (pips)": round(float(np.mean(cont)), 2) if cont else np.nan}
    return out


def seasonal_atr(d15):
    """同じ日本時間の時刻の、直近20日の足の値幅の平均 (その日より前だけ)"""
    rng = d15.High - d15.Low
    key = d15.jst_h.values * 4 + (d15.index.minute.values // 15)
    s = pd.Series(rng.values, index=d15.index)
    out = s.groupby(key).transform(lambda x: x.shift(1).rolling(20, min_periods=10).mean())
    # ATR(14) と同じ大きさになるよう、全体の比で合わせる (損切りの平均の幅は同じにして、時間帯の違いだけを入れる)
    scale = float(d15.atr.median() / out.median())
    return out * scale


def supertrend_flip(d15, n=10, k=3.0):
    h, l, c = d15.High.values, d15.Low.values, d15.Close.values
    tr = np.maximum.reduce([h - l, np.abs(h - np.r_[np.nan, c[:-1]]), np.abs(l - np.r_[np.nan, c[:-1]])])
    atr = pd.Series(tr).rolling(n).mean().values
    mid = (h + l) / 2
    ub, lb = mid + k * atr, mid - k * atr
    fu, fl = ub.copy(), lb.copy(); dirn = np.ones(len(c), int)
    for i in range(1, len(c)):
        fu[i] = ub[i] if (np.isnan(fu[i - 1]) or ub[i] < fu[i - 1] or c[i - 1] > fu[i - 1]) else fu[i - 1]
        fl[i] = lb[i] if (np.isnan(fl[i - 1]) or lb[i] > fl[i - 1] or c[i - 1] < fl[i - 1]) else fl[i - 1]
        dirn[i] = 1 if c[i] > fu[i - 1] else (-1 if c[i] < fl[i - 1] else dirn[i - 1])
    flip = np.r_[0, np.where(np.diff(dirn) != 0, dirn[1:], 0)]
    return flip


def tsmom(dd, look, cost=0.003):
    """毎日 (日本時間の朝) に過去 look 日の騰落の向きで1日持つ。R は 1日の ATR 単位"""
    c = dd.Close
    sig = np.sign(c - c.shift(look))
    ret = c.shift(-1) - c
    R = (sig * ret - cost * (sig != sig.shift(1)).astype(float)) / dd.atr
    t = pd.DataFrame({"entry": dd.index[1:], "R": R.values[:-1]}).dropna()
    return t[t.R.abs() < 50]


def main():
    t0 = time.time()
    m1 = m1data.load(years=list(range(2004, 2027)))
    print("1分足", len(m1), flush=True)
    d15 = zoo.bars(m1, "15min")
    print("15分足", len(d15), round(time.time() - t0), "秒", flush=True)
    old = ft.PER_DAY; ft.PER_DAY = 96
    tl = ft.trendline_signal(d15, big=3, mid=.5)
    ft.PER_DAY = old
    trend = ft.trend(d15, 3, .5)
    op = ophours(d15)
    sig_a = np.where(op, tl, 0)
    mh = macd_hist(d15.Close)
    cross = np.where((mh > 0) & (mh.shift(1) <= 0), 1, np.where((mh < 0) & (mh.shift(1) >= 0), -1, 0))
    sig_c = np.where(op & (cross == trend) & (trend != 0), cross, 0)

    L = ["# テクニカルの使い方の見直し (2026-12-13)", "",
         "利用者『テクニカル分析をうまく使えているか、ちゃんと考えておいて。様々なテクニカルの調査と使い方も』。研究だけで、通知・売買の決まり・本番の設定は変えていない。",
         "データ: 1分足 2004〜2026 (data-m1)。作る期間 = 2004〜2015、確かめる期間 = 2016〜。手数料は研究所と同じ (往復0.2pips×時間帯の倍率+滑り0.1pips)。",
         "決済は本番と同じ『損1・2Rで建値・追4』(断りのない所)。『適当』= 同じ年・同じ日本時間の時刻の中で、合図の足だけを入れ替えて入った場合 (向きはそのまま、3回の平均)。",
         "t 値は同じ日の取引をまとめて計算 (同じ日の取引は独立でないため、1回ずつ数えると大きく出る)。", ""]

    # A3 / 組織A・C の基準
    sa, ta = row("組織A (15分足の転換ライン・流れ3日+半日)", d15, sig_a)
    sc, tc = row("組織C に近い形 (15分足の MACD ヒストグラムの0越え・流れ3日+半日)", d15, sig_c)
    a3 = part_a3(ta)
    print("A3", a3, sa, sc, flush=True)

    # A1
    fams = [(nm, s) for nm, s in zoo.families(d15, "15min")]
    a1 = part_a(d15, fams)
    a1.to_csv(os.path.join(os.path.dirname(OUT), "ta_review_a1.csv"), index=False)
    a2 = part_a2(d15)
    print(a2, flush=True)

    # B
    plan = []
    vr = variance_ratio(d15.Close).values
    s, _ = row(PLAN[0], d15, np.where(vr > 1, sig_a, 0)); plan.append(s)
    s2s = dict(fams)["2σ逆張り"]
    s, _ = row("(比べる元) 2σ逆張り 運用時間", d15, np.where(op, s2s, 0)); base2s = s
    s, _ = row(PLAN[1], d15, np.where(op & (vr < 1), s2s, 0)); plan.append(s)
    sv, _ = row("(参考) 分散比が1より小さい時だけ 組織Aの転換ライン", d15, np.where(vr <= 1, sig_a, 0))

    dd = zoo.bars(m1, "1D")
    for k, (a, b) in zip((2, 3), ((20, 10), (55, 20))):
        t = donchian_daily(dd, a, b); st = stats(t); st["name"] = PLAN[k]; plan.append(st)
    for k, (f, to, side) in zip((4, 5), ((9, 15, 1), (22, 4, -1))):
        t = session_trades(d15, f, to, side); st = stats(t); st["name"] = PLAN[k]
        y = t.entry.dt.year
        st["pips_b"] = round(float(t.pips[y <= 2015].mean()), 2); st["pips_c"] = round(float(t.pips[y >= 2016].mean()), 2)
        plan.append(st)
    rl = round_level_test(m1, 0.0, 0.37)
    print("B4", rl, flush=True)
    rl_b = round_level_test(m1[m1.index.year <= 2015], 0.0, 0.37)
    rl_c = round_level_test(m1[m1.index.year >= 2016], 0.0, 0.37)
    plan.append({"name": PLAN[6], "note": "下の表"}); plan.append({"name": PLAN[7], "note": "下の表"})

    sat = seasonal_atr(d15)
    for k, sig in zip((8, 9), (sig_a, sig_c)):
        dS = d15.copy(); dS["atr"] = sat.values
        dS = dS[dS.atr > 0]
        sg = pd.Series(sig, index=d15.index).reindex(dS.index).fillna(0).astype(int).values
        s, _ = row(PLAN[k], dS, sg, rand=False); plan.append(s)
    st_flip = supertrend_flip(d15)
    s, _ = row(PLAN[10], d15, np.where(op & (st_flip == trend) & (trend != 0), st_flip, 0)); plan.append(s)
    ovl = pd.Series(np.where(op & (st_flip == trend) & (trend != 0), st_flip, 0))
    for k, lk in zip((11, 12), (20, 60)):
        t = tsmom(dd, lk); st = stats(t); st["name"] = PLAN[k]; plan.append(st)

    # 重なり: スーパートレンドの合図の何割が、前後1時間に転換ライン・20本ブレイクのどちらかと同じ向きか
    br20 = pd.Series(dict(fams)["ブレイク20本"])
    stf = ovl.values; idx = np.flatnonzero(stf)
    sw = pd.Series(tl).replace(0, np.nan).ffill(limit=4).bfill(limit=4).fillna(0).values
    sb = br20.replace(0, np.nan).ffill(limit=4).bfill(limit=4).fillna(0).values
    overlap = float(np.mean([(sw[i] == stf[i]) or (sb[i] == stf[i]) for i in idx])) if len(idx) else np.nan

    # ------------------------------------------------------------------ 報告
    def fmt(r):
        g = lambda k: r.get(k, np.nan)
        s = f"{g('n_year')} 回/年 | 作る {g('build'):+.3f} / 確かめ {g('check'):+.3f}R | 勝率 {g('win_b'):.0%}/{g('win_c'):.0%} | t {g('t_b')}/{g('t_c')} | プラスの年 {g('plus_years')}"
        if "rand_b" in r and not pd.isna(r.get("rand_b")):
            s += f" | 適当 {g('rand_b'):+.3f}/{g('rand_c'):+.3f} → 上乗せ {g('edge_b'):+.3f}/{g('edge_c'):+.3f}"
        return s

    L += ["## A. 今の使い方の点検", "",
          f"### A0. 本番の作戦の基準 (23年・運用時間)",
          f"- {sa['name']}: {fmt(sa)}",
          f"- {sc['name']}: {fmt(sc)}", "",
          "### A1. 『適当に入った場合』を引くと何が残るか (15分足・運用時間・39種)", ""]
    a1v = a1.dropna(subset=["rand_b"])
    both_raw = int(((a1v.build > 0) & (a1v.check > 0)).sum())
    both_edge = int(((a1v.edge_b > 0) & (a1v.edge_c > 0)).sum())
    L += [f"- 適当に入った場合の平均: 作る {a1v.rand_b.mean():+.3f}R / 確かめ {a1v.rand_c.mean():+.3f}R (この決済の形そのものの成績。期間で {a1v.rand_c.mean() - a1v.rand_b.mean():+.3f}R の差)",
          f"- テクニカルそのものの平均: 作る {a1v.build.mean():+.3f}R / 確かめ {a1v.check.mean():+.3f}R",
          f"- 両期間でプラス: {both_raw}/{len(a1v)} 種。適当より両期間で良い: {both_edge}/{len(a1v)} 種", "",
          "| テクニカル | 回/年 | 作る | 確かめ | 適当 作る | 適当 確かめ | 上乗せ 作る | 上乗せ 確かめ | t 確かめ |", "|---|---|---|---|---|---|---|---|---|"]
    for r in a1v.sort_values("edge_c", ascending=False).itertuples():
        L.append(f"| {r.name} | {r.n_year} | {r.build:+.3f} | {r.check:+.3f} | {r.rand_b:+.3f} | {r.rand_c:+.3f} | {r.edge_b:+.3f} | {r.edge_c:+.3f} | {r.t_c} |")
    L += ["", "### A2. テクニカルは『向き』より『値動きの大きさ』を当てる (次の4時間・順位相関、15分足 2005〜)", "",
          "| テクニカル | 向き 作る | 向き 確かめ | 値幅 作る | 値幅 確かめ |", "|---|---|---|---|---|"]
    for r in a2.itertuples(index=False):
        L.append("| " + " | ".join(str(v) for v in r) + " |")
    L += ["", f"### A3. t 値の数え方 (組織A)", f"- 1回ずつ独立とみた t = {a3['naive']}、日ごとにまとめた t = {a3['day']}", ""]

    L += ["## B. 新しいテクニカル・使い方 (先に決めた13個だけ)", ""]
    for r in plan:
        if "note" in r:
            continue
        extra = f" | 1回の平均 {r['pips_b']:+.2f}/{r['pips_c']:+.2f} pips" if "pips_b" in r else ""
        L.append(f"- **{r['name']}**: {fmt(r)}{extra}")
    L += [f"- (比べる元) 2σ逆張り 運用時間: {fmt(base2s)}", f"- (参考) 分散比が1以下の時だけ 組織A: {fmt(sv)}",
          f"- スーパートレンドの合図のうち、前後1時間に転換ラインか20本ブレイクが同じ向きで出ていた割合: {overlap:.0%}", "",
          "### B4. 大台 (00) と普通の値 (37) の比べ (5分足・下から5銭以内に近づいてから60分)", "",
          "| 期間 | 値 | 近づいた回数 | 抜けた割合 | 跳ね返った割合 | 抜けた後30分の伸び (pips) |", "|---|---|---|---|---|---|"]
    for per, x in (("23年", rl), ("作る", rl_b), ("確かめ", rl_c)):
        for tag, v in x.items():
            L.append(f"| {per} | {tag} | {v['近づいた回数']} | {v['抜けた割合']:.1%} | {v['跳ね返った割合']:.1%} | {v['抜けた後30分の伸び (pips)']} |")
    L += ["", f"計算 {round(time.time() - t0)} 秒"]
    with open(OUT, "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
