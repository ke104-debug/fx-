"""5分足×ロンドン・NYの始まり (組織E 候補) の追加の確かめ (2026-12-05 利用者の承認『1,2,3』の2)。
1. 偽物の相場: 1分足を『日』ごとに切り、同じ曜日どうしで順番を入れ替える (1日の中の動き・時間帯の癖は残り、日をまたぐ流れは壊れる)。
   本物より偽物の方が良い/同じなら、成績は偶然か時間帯の癖だけ。3回
2. 組織A との重なり: 同じ時に持っている割合・日ごとの成績の相関
使い方: python tools/study_short_fake.py <作業フォルダ (mtf.pkl, mtf_state.pkl, sess_5min_ロン+NY の結果)>"""
import sys, pickle, subprocess, os
import numpy as np, pandas as pd

sys.path.insert(0, ".")
S = sys.argv[1]
from fxpred import explore as ex, flowtiming as ft  # noqa: E402

res = pickle.load(open(S + "/mtf.pkl", "rb"))
m = res["m1"].copy()
m.index = m.index.as_unit("ns")
lc = np.log(m.Close.values)
day = m.index.normalize()
ret = np.diff(lc, prepend=lc[0])
rel = {k: (np.log(m[k].values) - lc) for k in ("Open", "High", "Low")}       # 足の中の形 (終値との差)
days = pd.Index(day.unique())
wd = days.weekday
for k in range(3):
    rng = np.random.default_rng(100 + k)
    perm = {}
    for w in range(7):
        ds = days[wd == w]
        perm.update(dict(zip(ds, rng.permutation(ds))))
    # 新しい並び: 各日の場所に、入れ替え先の日の動き (時刻は1日の中の時刻をそのまま)
    pos = pd.Series(np.arange(len(m)), index=m.index)
    parts, times = [], []
    grp = pos.groupby(day)
    gidx = {d: g.values for d, g in grp}
    for d in days:
        src = gidx[perm[d]]
        parts.append(src)
        times.append(d + (m.index[src] - perm[d]))
    src = np.concatenate(parts); tt = pd.DatetimeIndex(np.concatenate([t.values for t in times]), tz="UTC")
    r = ret[src].copy(); r[0] = 0
    nc = lc[0] + np.cumsum(r)
    f = pd.DataFrame({"Close": np.exp(nc)}, index=tt)
    for c_ in ("Open", "High", "Low"):
        f[c_] = np.exp(nc + rel[c_][src])
    f = f[["Open", "High", "Low", "Close"]]
    f = f[~f.index.duplicated()].sort_index()
    d5 = ex.bars(tf="5min", src=f.copy())
    ft.PER_DAY = 288
    sig = ft.trendline_signal(d5, big=3.0, mid=0.5); trd = ft.trend(d5, 3.0, 0.5)
    fk = {"m1": f, "5min": pd.DataFrame({"atr": d5.atr.values, "sig": sig, "trend": trd, "Close": d5.Close.values}, index=d5.index)}
    fd = f"{S}/fake{k}"
    os.makedirs(fd, exist_ok=True)
    pickle.dump(fk, open(f"{fd}/mtf.pkl", "wb"))
    out = subprocess.run([sys.executable, "tools/study_short_sessions.py", fd, "5min", "4", "0.4"], capture_output=True, text=True).stdout
    print(f"偽物 #{k + 1}:\n" + "\n".join(x for x in out.splitlines() if "ロンドン+NY" in x or "3つ" in x), flush=True)

# 組織A との重なり
a = pd.read_pickle(f"{S}/mtf_state.pkl")[["time", "A", "A_exit"]]
e = pd.read_pickle(f"{S}/sess_5min_ロン_4_0.4.pkl") if os.path.exists(f"{S}/sess_5min_ロン_4_0.4.pkl") else None
if e is not None:
    ai = pd.IntervalIndex.from_arrays(a.time.astype("int64"), a.A_exit.astype("int64"), closed="left")
    et = e.time.astype("int64").values
    over = np.array([ai.contains(x).any() for x in et])
    print(f"\n組織E 候補の取引 {len(e)}回のうち、組織A を持っている間に入った割合 {over.mean():.0%}")
    da = a.groupby(a.time.dt.date).A.sum(); de = e.groupby(e.time.dt.date).R.sum()
    j = pd.concat([da, de], axis=1).fillna(0)
    print(f"日ごとの成績の相関 {j.corr().iloc[0, 1]:+.2f}・両方合わせた 1日のR {(j.sum(axis=1).sum()) / (j.index.size):+.3f} (取引のあった日の平均)")
    for nm, w in (("持っている間", e[over]), ("持っていない時", e[~over])):
        y = w.time.dt.year
        print(f"  組織A を{nm}: {len(w)}回 {w.R.mean():+.3f}R (作る {w.R[y <= 2015].mean():+.3f} / 確かめ {w.R[y >= 2016].mean():+.3f})")
