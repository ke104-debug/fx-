"""作戦の候補ごとに、23年分の取引の表を作る (0.2pips)。判断は確定した足、入るのは次の足"""
import sys, pickle, numpy as np, pandas as pd
sys.path.insert(0, "/home/user/fx-")
from fxpred import explore as ex, m1data, flowtiming as ft, quest, million as mi
m1 = m1data.load()
T = {}
def add(name, t):
    T[name] = t; print(f"{name}: {len(t)}回 平均{t.R.mean():+.3f}R", flush=True)
# ---- 15分足: 流れ×タイミング (組織A・B など)、決済・重ね持ち・状態の違い
d = ex.bars(tf="15min", src=m1); d = d[d.atr > 0]
act = (d.jst_h.values >= 10) | (d.jst_h.values < 1)
allday = np.ones(len(d), bool)
for big, mid in ((2, .5), (3, .5), (5, 1), (10, 2), (20, 1)):
    sig = ft.trendline_signal(d, big=big, mid=mid)
    good = ft.good_state(d, sig)
    for tr_, hold in ((2, 96), (4, 384)):
        for filt, s in (("全部", sig), ("状態良", np.where(good, sig, 0))):
            for stack in (False, True):
                for tz, ac in (("運用時間", act), ("24時間", allday)):
                    nm = f"15分 流れ×タイミング {big}日+{mid}日 追{tr_}/{hold}本 {filt} {'重ね' if stack else '1つ'} {tz}"
                    add(nm, mi.trades(d, s, nm, trail=tr_, hold=hold, stack=stack, act=ac))
# ---- 1時間足: 流れ×タイミング、急変に付いていく
h = ex.bars(tf="1h", src=m1); h = h[h.atr > 0]
acth = (h.jst_h.values >= 10) | (h.jst_h.values < 1)
for big, mid in ((3, .5), (5, 1), (20, 2)):
    ft.PER_DAY = 24
    sig = ft.trendline_signal(h, big=big, mid=mid)
    for tr_, hold in ((2, 48), (4, 240)):
        for stack in (False, True):
            nm = f"1時間 流れ×タイミング {big}日+{mid}日 追{tr_}/{hold}本 {'重ね' if stack else '1つ'}"
            add(nm, mi.trades(h, sig, nm, trail=tr_, hold=hold, stack=stack))
ft.PER_DAY = 96
r = h.Close.diff(); sd = r.rolling(480).std(); c = h.Close
z = np.maximum.reduce([(r / sd).abs(), ((c - c.shift(3)) / (sd * np.sqrt(3))).abs(), ((c - c.shift(24)) / (sd * np.sqrt(24))).abs()])
side = np.sign(c - c.shift(3)); up = (c.ewm(span=480).mean().diff() > 0)
for zt in (2.5, 3.5, 5.0):
    for al in (True, False):
        sig = np.where((z >= zt) & ((~al) | ((side > 0) == up)), side, 0).astype(int)
        for sl, tp, tr_, hold in ((1.5, 3, 0, 24), (1.5, 0, 3, 72)):
            nm = f"1時間 急変に付いていく {zt}σ {'流れ方向' if al else '両方'} {'利確3' if tp else '伸ばす'}"
            add(nm, mi.trades(h, sig, nm, sl=sl, tp=tp, trail=tr_, be=0, hold=hold, stack=False, act=acth))
# ---- 日足: 流れ買い・流れ売り・高値更新 (スワップ込み、quest)
quest.COST = 0.2
hh = h[["Open", "High", "Low", "Close"]]; dd = quest.daily(hh)
for kind, a, b in (("ema", 10, 50), ("ema", 20, 100), ("donchian", 20, 0), ("donchian", 55, 0)):
    for trail in (3.0, 5.0):
        for only in (1, None):
            t = quest.fam_trend(hh, dd, kind=kind, fast=a, slow=b, n=a, trail=trail, sl=2.0, only=only)
            nm = f"日足 流れ{'買い' if only else '売買'} {kind}{a}/{b} 追{trail:g}"
            t["key"] = nm; t["time"] = pd.to_datetime(t.time, utc=True) + pd.Timedelta(hours=1); t["exit_time"] = pd.to_datetime(t.exit_time, utc=True)
            add(nm, t[["time", "exit_time", "key", "R", "risk_pips", "price"]])
pickle.dump(T, open("trades.pkl", "wb"))
print("作戦の候補", len(T))
