"""2027-01-01 年始の休場中の研究 (利用者『4日まで相場動かないわけだし、あらゆることを研究して』)。結果 reports/newyear_study.md
問い・向き・時刻・合格の線は結果を見る前に固定。過去の研究 (journal/lab_memory.csv) で答えの出たものは入れていない。
期間: 〜2011 / 2012〜2019 / 2020〜。data/m1 に USDJPY・EURJPY・EURUSD、jpholiday・holidays・lightgbm が要る。
合格の線: 3期間すべてプラス・全体の t が『試した数だけ偶然を引いた時の一番良い値の95%点』より上・プラスの年7割以上・上位5%の勝ちを除いてもプラス"""
import sys

sys.path.insert(0, ".")
import numpy as np
import pandas as pd

from fxpred import evolve, m1data

PIP = 0.01
OUT, TESTS = [], []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); OUT.append(s)


def tt(v):
    v = np.asarray(v, float)
    return v.mean() / v.std(ddof=1) * len(v) ** .5 if len(v) > 5 and v.std() > 0 else 0.


def judge(name, x, unit="pips", count=True):
    """x: 入った時刻を目次にした、費用込みの成績。同じ日の取引は1日にまとめてから t を出す (重なりで甘くしない)"""
    x = x.dropna()
    if len(x) < 30:
        say(f"{name:46s} {len(x)}回 (少なすぎる)"); return
    y = x.index.year
    s = [x[y < 2012], x[(y >= 2012) & (y < 2020)], x[y >= 2020]]
    day = x.groupby(x.index.floor("D")).sum()
    yr = x.groupby(y).sum()
    t = tt(day)
    trim = x[x <= x.quantile(.95)].mean()
    ok = all(len(v) and v.mean() > 0 for v in s) and (yr > 0).mean() >= .7 and trim > 0
    say(f"{name:46s} {len(x):6d}回 | " + " | ".join(f"{v.mean():+7.3f}" if len(v) else "   なし" for v in s)
        + f" | 全 {x.mean():+7.3f}{unit} 勝率{(x > 0).mean():.0%} t{t:5.2f} 年 {(yr > 0).sum()}/{len(yr)} 上位5%除く {trim:+.3f}")
    if count:
        TESTS.append((name, t, ok))


M = {p: m1data.load(pair=p) for p in ("USDJPY", "EURJPY", "EURUSD")}
U = M["USDJPY"]
J = "Asia/Tokyo"

# ------------------------------------------------------------ A 通貨どうしの先回り
say("\n## A 先に動いた通貨にドル円が付いていくか (5・15・60分)")
say("ユーロドルとユーロ円から計算したドル円と、実際のドル円のずれ。ずれが直近20日の上下1%より大きい時に、ずれが埋まる向きへ入る。費用 往復0.7pips・日本時間 9〜24時")
c = pd.concat({p: m.Close for p, m in M.items()}, axis=1, sort=True).dropna()
o = U.Open.reindex(c.index)
jh = c.index.tz_convert(J).hour
gap = c.EURJPY / c.EURUSD - c.USDJPY
n20 = 20 * 1380
q = gap.rolling(n20, min_periods=n20 // 2)
hi, lo = q.quantile(.99).shift(), q.quantile(.01).shift()
ip = pd.Series(np.arange(len(U)), index=U.index).reindex(c.index).values
UO, UT = U.Open.values, U.index.values


def hold(mask, side, mins, cost=.7):
    """mask の足の次の足の始値で入り、mins 分後の始値で出る。持っている間は次に入らない"""
    res, free = [], -1
    for k in np.flatnonzero(mask):
        i = int(ip[k]) + 1
        if i <= free or i + mins >= len(UO):
            continue
        j = np.searchsorted(UT, UT[i] + np.timedelta64(mins, "m"))
        if j >= len(UO) or UT[j] - UT[i] > np.timedelta64(mins + 10, "m") or UT[i] - c.index.values[k] > np.timedelta64(5, "m"):
            continue
        res.append((U.index[i], side[k] * (UO[j] - UO[i]) / PIP - cost)); free = j
    return pd.Series([r[1] for r in res], index=pd.DatetimeIndex([r[0] for r in res])) if res else pd.Series(dtype=float, index=pd.DatetimeIndex([]))


act = (jh >= 9)
sg = np.where(gap > hi, 1, np.where(gap < lo, -1, 0))
for h in (5, 15, 60):
    judge(f"A1 三通貨のずれが埋まる {h}分", hold((sg != 0) & act, sg, h))
say("ユーロドルだけが先に動いた時 (15分でユーロドルが2σ以上・ドル円は0.5σ以内)、ドルの向きにドル円が付いていくか")
r15 = c.pct_change(15, fill_method=None)
sd = r15.rolling(n20, min_periods=n20 // 2).std().shift()
z = r15 / sd
lead = np.where((z.EURUSD.abs() >= 2) & (z.USDJPY.abs() <= .5), -np.sign(z.EURUSD), 0)
for h in (15, 60, 240):
    judge(f"A2 ユーロドルに遅れて付く {h}分", hold((lead != 0) & act, lead, h))

# ------------------------------------------------------------ B 時間帯のつながり
say("\n## B 前の市場の向きは次の市場に続くか (費用0.7pips)")
say("東京 9-15時・欧州 16-21時・NY 22-翌2時。前の市場の動きの向きに付く。逆らう場合は符号が反対")
t = U.index.tz_convert(J)
fx = pd.DataFrame({"d": t.tz_localize(None).normalize(), "m": t.hour * 60 + t.minute, "o": U.Open.values})
P = {}
for hm in (9, 15, 16, 21, 22, 2):
    w = fx[(fx.m >= hm * 60) & (fx.m < hm * 60 + 10)].groupby("d").o.first()
    P[hm] = w
P[2] = P[2].copy(); P[2].index = P[2].index - pd.Timedelta(days=1)
W = pd.DataFrame(P); W = W[W.index.dayofweek < 5]
mv = {"東京": (W[9], W[15]), "欧州": (W[16], W[21]), "NY": (W[22], W[2])}
pv = {"東京→欧州": (mv["東京"], mv["欧州"], 0), "欧州→NY": (mv["欧州"], mv["NY"], 0), "東京→NY": (mv["東京"], mv["NY"], 0), "前日NY→東京": (mv["NY"], mv["東京"], 1)}
for nm, (a, b, sh) in pv.items():
    d = (a[1] - a[0]).shift(sh)
    big = d.abs() > d.abs().rolling(250, min_periods=100).quantile(.7).shift()
    for lab, m in (("すべて", d != 0), ("大きく動いた日だけ", big)):
        raw = (np.sign(d) * (b[1] - b[0]) / PIP)[m]
        judge(f"B {nm} 付く {lab}", raw - .7)
        judge(f"B {nm} 逆らう {lab}", -raw - .7)

# ------------------------------------------------------------ C 機械学習 (毎年作り直す)
say("\n## C 保留だった機械学習 (1時間足の向き) を、毎年過去だけで学び直して確かめる")
say("2012年から1年ずつ前進。入る強さはその前の2年で決める。日本時間 8〜24時だけ・費用 0.7pips (前の検証は 0.3pips・全部の時間)")
import warnings; warnings.filterwarnings("ignore")
import lightgbm as lgb
from fxpred.lab_topics2 import _feat19
h1 = U.resample("1h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
for H in (1, 4):
    f = _feat19(h1)
    ent, ex = h1.Open.shift(-1), h1.Close.shift(-H)
    ok = (pd.Series(h1.index, index=h1.index).shift(-H) - h1.index) <= pd.Timedelta(hours=H)
    d = f.assign(pips=((ex - ent) / PIP).where(ok)).dropna()
    hour_in = (d.index + pd.Timedelta(hours=1)).tz_convert(J).hour
    d = d[(hour_in >= 8) & (hour_in <= 24 - H)]
    X, parts, acc = list(f.columns), [], []
    for y in range(2012, 2027):
        cut = pd.Timestamp(f"{y}-01-01", tz="UTC")
        tr, va, te = d[d.index < cut - pd.DateOffset(years=2)], d[(d.index >= cut - pd.DateOffset(years=2)) & (d.index < cut - pd.Timedelta(days=2))], d[d.index.year == y]
        m = lgb.LGBMClassifier(n_estimators=800, learning_rate=.02, num_leaves=15, min_child_samples=500, subsample=.8, subsample_freq=1, colsample_bytree=.8, reg_lambda=5., verbose=-1, random_state=1, n_jobs=2)
        m.fit(tr[X], tr.pips > 0, eval_set=[(va[X], va.pips > 0)], callbacks=[lgb.early_stopping(80, verbose=False)])
        a, b = m.predict_proba(va[X])[:, 1] - .5, m.predict_proba(te[X])[:, 1] - .5
        sc = {th: (np.sign(a) * va.pips.values - .7)[np.abs(a) > th].mean() for th in (0, .01, .02, .03, .05) if (np.abs(a) > th).sum() >= 200}
        th = max(sc, key=sc.get)
        k = np.abs(b) > th
        parts.append(pd.Series((np.sign(b) * te.pips.values - .7)[k], index=te.index[k])); acc.append(((b > 0) == (te.pips.values > 0)).mean())
    x = pd.concat(parts)
    say(f"{H}時間先: 向きの正解率 {np.mean(acc):.1%}")
    # 2012年以降しか無いので、期間の合格は 2012〜2019 と 2020〜 だけ
    y = x.index.year; t0 = tt(x.groupby(x.index.floor('D')).sum()); g = x.groupby(y).sum()
    tr_ = x[x <= x.quantile(.95)].mean()
    say(f"C 機械学習 {H}時間 {len(x)}回 | 2012-19 {x[y < 2020].mean():+.3f} | 2020- {x[y >= 2020].mean():+.3f} | 全 {x.mean():+.3f}pips t{t0:.2f} 年 {(g > 0).sum()}/{len(g)}")
    TESTS.append((f"C 機械学習 {H}時間", t0, x[y < 2020].mean() > 0 and x[y >= 2020].mean() > 0 and (g > 0).mean() >= .7 and tr_ > 0))

# ------------------------------------------------------------ D A部・B部をどの場面で使うか
say("\n## D 今のA部・B部は、どんな日に弱いか (費用0.5pips込みのR)")
bars = evolve.splice(m1data.resample(U, "15min")[["Open", "High", "Low", "Close"]], pd.read_csv(evolve.BARS, index_col=0, parse_dates=True))
D15 = evolve.prepare(bars)
cache = {}
AB = pd.concat([evolve.trades(D15, g, cache).assign(org=k) for k, g in evolve.BENCH.items()]).sort_values("time_utc")
AB = AB[AB.time_utc.dt.year >= 2004].reset_index(drop=True)
AB["jd"] = (AB.time_utc.dt.tz_convert(J) - pd.Timedelta(hours=7)).dt.tz_localize(None).dt.normalize()
import holidays as hd
import jpholiday
jp = {pd.Timestamp(a) for y in range(2003, 2028) for a, _ in jpholiday.year_holidays(y)}
us = {pd.Timestamp(a) for a in hd.NYSE(years=range(2003, 2028))}
md = AB.jd.dt.month * 100 + AB.jd.dt.day


def scene(nm, mask):
    a, b = AB[mask], AB[~mask]
    per = [a[(a.jd.dt.year >= u) & (a.jd.dt.year < v)].R.mean() for u, v in ((2004, 2012), (2012, 2020), (2020, 2030))]
    da, db = a.groupby("jd").R.sum(), b.groupby("jd").R.sum()
    diff = (da.mean() - db.mean()) / np.sqrt(da.var() / len(da) + db.var() / len(db))
    say(f"D {nm:34s} {len(a):5d}回 1回 {a.R.mean():+.3f}R (ほか {b.R.mean():+.3f}R) 期間 " + " / ".join(f"{p:+.2f}" for p in per) + f" 勝率{(a.R > 0).mean():.0%} ほかの日との差 t{diff:+.2f}")
    TESTS.append((f"D {nm}", abs(diff), False))


say(f"全部: {len(AB)}回 1回 {AB.R.mean():+.3f}R")
scene("日本の祝日", AB.jd.isin(jp)); scene("米国の祝日", AB.jd.isin(us))
scene("年末 12/20〜12/31", (md >= 1220) & (md <= 1231)); scene("年始 1/2〜1/10", (md >= 102) & (md <= 110))
scene("お盆 8/10〜8/20", (md >= 810) & (md <= 820))
# 前の日までの荒さ (日の値幅の20日平均 ÷ 250日平均) の上位・下位3分の1
dd = U.resample("1D").agg({"High": "max", "Low": "min"}).dropna(); dd = dd[dd.index.dayofweek < 5]
rr = (dd.High - dd.Low); v = (rr.rolling(20).mean() / rr.rolling(250).mean()).shift()
v.index = v.index.tz_localize(None); AB["v"] = v.reindex(AB.jd).values
qs = v.expanding(500).quantile(1 / 3).reindex(AB.jd).values, v.expanding(500).quantile(2 / 3).reindex(AB.jd).values
scene("直近1か月が荒い時", AB.v.values > qs[1]); scene("直近1か月が静かな時", AB.v.values < qs[0])
# 連敗の後 (その時までに終わった取引だけを見る)
done = AB.sort_values("exit_utc"); ex, rv = done.exit_utc.values, (done.R.values > 0)
k = np.searchsorted(ex, AB.time_utc.values, side="right")
l3 = np.array([i >= 5 and not rv[i - 5:i].any() for i in k]); w1 = np.array([i >= 1 and rv[i - 1] for i in k])
scene("直前に5連敗した後", pd.Series(l3, index=AB.index)); scene("直前の取引が勝ちの後", pd.Series(w1, index=AB.index))

say("\n## E 荒さに合わせて張りを変えると、利益のむらは減るか")
say("1日ごとの成績に、前の日までの自分の成績のばらつき (60日) の逆数を掛ける。上限2倍・平均の張りは同じにそろえる")
day = AB.groupby(AB.exit_utc.dt.floor("D")).R.sum(); day = day.reindex(pd.date_range(day.index[0], day.index[-1], freq="B", tz="UTC")).fillna(0)
s60 = day.rolling(60).std().shift(); wt = (s60.expanding(250).median() / s60).clip(.3, 2)
both = pd.DataFrame({"今": day, "荒さ合わせ": day * wt}).dropna(); both["荒さ合わせ"] *= 1 / wt.reindex(both.index).mean()
for cN in both:
    x = both[cN]; eq = x.cumsum(); g = x.groupby(x.index.year).sum()
    say(f"E {cN:8s} 1日 {x.mean():+.3f}R・むらに対する利益 {x.mean() / x.std() * 252 ** .5:.2f}・最大下落 {(eq - eq.cummax()).min():.0f}R・赤字の年 {(g < 0).sum()}/{len(g)}・直近3年 {x[x.index.year >= 2024].mean():+.3f}R")
df = both["荒さ合わせ"] / both["荒さ合わせ"].std() - both["今"] / both["今"].std()
say(f"E 差の t {tt(df):+.2f}"); TESTS.append(("E 荒さ合わせ", tt(df), False))

# ------------------------------------------------------------ F 年始の動き
say("\n## F 年始のドル円 (2005〜2026年、1/2〜1/10 の平日)")
yr = dd.copy(); yr["rng"] = (yr.High - yr.Low) / PIP; yr.index = yr.index.tz_localize(None)
base = yr.rng.rolling(60).median().shift()
for a, b in ((102, 103), (104, 105), (106, 110)):
    m = (yr.index.month * 100 + yr.index.day >= a) & (yr.index.month * 100 + yr.index.day <= b)
    z_ = (yr.rng / base)[m].dropna()
    say(f"F 1/{a % 100}〜1/{b % 100}: 1日の値幅は、直前60日の真ん中の {z_.median():.2f}倍 (多い年 {z_.max():.1f}倍・{z_.idxmax():%Y/%m/%d})・1.5倍以上 {(z_ >= 1.5).mean():.0%}")
cl = U.Close.resample("1D").last().dropna(); cl = cl[cl.index.dayofweek < 5]
chg = []
for y in range(2005, 2027):
    a, b = cl[cl.index < f"{y}-01-01"], cl[(cl.index >= f"{y}-01-02") & (cl.index <= f"{y}-01-10")]
    chg.append((y, (b.iloc[-1] - a.iloc[-1]) / PIP, (b.iloc[0] - a.iloc[-1]) / PIP))
chg = pd.DataFrame(chg, columns=["y", "w", "d"]).set_index("y")
say(f"F 年末の終わり → 1/10ごろ: 上げた年 {(chg.w > 0).sum()}/{len(chg)}・平均 {chg.w.mean():+.0f}pips (t {tt(chg.w):.1f})・動きの大きさの真ん中 {chg.w.abs().median():.0f}pips")
TESTS.append(("F 年始の向き", abs(tt(chg.w)), False))

# ------------------------------------------------------------ G 荒さの予想
say("\n## G 次の日の値幅は予想できるか (向きではなく大きさ)")
lr = np.log(yr.rng.clip(lower=5)); Z = pd.DataFrame({"d": lr.shift(), "w": lr.rolling(5).mean().shift(), "m": lr.rolling(22).mean().shift(), "y": lr}).dropna()
pr = []
for y in range(2010, 2027):
    tr, te = Z[Z.index.year < y], Z[Z.index.year == y]
    A = np.c_[np.ones(len(tr)), tr[["d", "w", "m"]]]; be = np.linalg.lstsq(A, tr.y, rcond=None)[0]
    pr.append(pd.Series(np.c_[np.ones(len(te)), te[["d", "w", "m"]]] @ be, index=te.index))
pr = pd.concat(pr); ac = Z.y.reindex(pr.index)
say(f"G 予想と実際の相関 {np.corrcoef(pr, ac)[0, 1]:.2f}・ずれの真ん中 {np.median(np.abs(np.exp(pr - ac) - 1)):.0%} (前の日と同じとみる場合 {np.median(np.abs(np.exp(Z.d.reindex(pr.index) - ac) - 1)):.0%})")

# ------------------------------------------------------------ H 保留の手がかりを、別の通貨で確かめる
say("\n## H 保留の手がかりは、別の通貨にも出るか (出れば本物らしい。ドル円は見つけた元なので数えない)")
say("費用: 8時台 1.2pips・ほか 0.7pips。ユーロドルは、ドル高に賭ける向きにそろえて符号を反対にする")
from fxpred import gotobi_live as gl
PT = {}
for p in M:
    tj = M[p].index.tz_convert(J); mm = tj.hour * 60 + tj.minute
    x = pd.DataFrame({"d": tj.tz_localize(None).normalize(), "m": mm, "o": M[p].Open.values})
    PT[p] = {hm: x[(x.m >= hm) & (x.m < hm + 10)].groupby("d").o.first() for hm in (480, 595, 600, 840, 1080, 1320)}
days = pd.DatetimeIndex(sorted(set(PT["USDJPY"][600].index))); days = days[days.dayofweek < 5]
biz = pd.Series([gl._biz(x, {h.date() for h in jp} | jp) for x in days], index=days)
bd = days[biz.values]; rk = pd.Series(1, index=bd).groupby([bd.year, bd.month]).cumcount(ascending=False)
me = pd.Series(days.isin(bd[rk.values < 3]), index=days); hol = pd.Series(days.isin(list(jp)), index=days)
for nm, side, a, b, m, cost in (("月末3日 10:00売り→14:00", -1, 600, 840, me, .7), ("月末3日 18:00買い→22:00", 1, 1080, 1320, me, .7), ("日本の休日 8:00売り→9:55", -1, 480, 595, hol, 1.2)):
    for p in M:
        k = -1 if p == "EURUSD" else 1; u = .0001 if p == "EURUSD" else .01
        r = (side * k * (PT[p][b] - PT[p][a]) / u - cost).reindex(days)[m.values]
        judge(f"H {p} {nm}", r, count=p != "USDJPY")

# ------------------------------------------------------------ I 5pips 利確×時刻 (保留だった候補)
say("\n## I 保留だった『出にくい時刻に入って 5pips 利確』を、毎年過去5年だけで選び直して確かめる")
say("各時刻の00分の次の足で入り、利確5pips・損切り 5/10/20pips・8時間で手じまい。費用 0.7pips・日本時間 9〜23時")
tj = U.index.tz_convert(J); st = np.flatnonzero((tj.minute == 0) & (tj.hour >= 9) & (tj.hour <= 23) & (tj.dayofweek < 5)); st = st[st + 481 < len(U)]
H_, L_, C_ = U.High.values, U.Low.values, U.Close.values; rows = []
hh, yy = np.asarray(tj.hour), np.asarray(tj.year)
for i in st:
    j = i + 1 + int(np.searchsorted(UT[i + 1:i + 481], UT[i] + np.timedelta64(480, "m"))); e_ = UO[i + 1]; h_, l_ = H_[i + 1:j], L_[i + 1:j]
    if len(h_) < 60: continue
    for sd_ in (1, -1):
        en = e_ + sd_ * .007
        up = (h_ >= en + .05) if sd_ > 0 else (l_ <= en - .05); kt = int(up.argmax()) if up.any() else 10 ** 6
        for sl in (5, 10, 20):
            dn = (l_ <= en - sl * PIP) if sd_ > 0 else (h_ >= en + sl * PIP); ks = int(dn.argmax()) if dn.any() else 10 ** 6
            rows.append((i, hh[i], yy[i], sd_, sl, 5. if kt < ks else -float(sl) if ks < 10 ** 6 else (C_[j - 1] - en) / PIP * sd_))
T5 = pd.DataFrame(rows, columns=["i", "h", "y", "s", "sl", "p"])
g5 = T5.groupby(["h", "s", "sl", "y"]).p.agg(["sum", "count"]); parts = []
for y in range(2009, 2027):
    pa = g5[(g5.index.get_level_values("y") < y) & (g5.index.get_level_values("y") >= y - 5)].groupby(["h", "s", "sl"]).sum()
    b_ = (pa["sum"] / pa["count"]).idxmax(); z5 = T5[(T5.h == b_[0]) & (T5.s == b_[1]) & (T5.sl == b_[2]) & (T5.y == y)]
    parts.append(pd.Series(z5.p.values, index=U.index[z5.i.values]))
al = T5.groupby(["h", "s", "sl"]).p.mean(); say(f"I 90通りのうち23年の平均がプラス: {(al > 0).sum()}通り・一番良いもの {al.max():+.2f}pips")
judge("I 毎年選び直し", pd.concat(parts))

# ------------------------------------------------------------ 判定
rng = np.random.default_rng(0)
line = float(np.quantile([np.abs(rng.normal(size=len(TESTS))).max() for _ in range(4000)], .95))
say(f"\n## 判定\n{len(TESTS)}通り。偶然でも一番良い t は 95% の確率で {line:.2f} まで出る")
for n, tv, ok in sorted(TESTS, key=lambda v: -v[1])[:8]:
    say(f"- {n}: t {tv:.2f} " + ("合格" if ok and tv > line else "線を越えた差 (売買の合格ではない)" if tv > line and n[0] in "DEF" else "届かない"))
open("/tmp/newyear.txt", "w").write("\n".join(OUT))
