"""テクニカルの見直し (tools/ta_review.py) の後から確かめ: 分散比が小さい時だけの組織A を設定27通り・ADX と重ねて。後知恵なので記録だけ (2026-12-13)"""
import sys, types, os
sys.modules.setdefault("yfinance", types.ModuleType("yfinance"))
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tools"))
import numpy as np, pandas as pd
import ta_review as tr
from fxpred import m1data, zoo, flowtiming as ft
m1 = m1data.load(years=list(range(2004, 2027)))
d = zoo.bars(m1, "15min")
ft.PER_DAY = 96
tl = ft.trendline_signal(d, big=3, mid=.5)
op = tr.ophours(d); sa = np.where(op, tl, 0)
def dd(t):
    c = t.sort_values("exit").R.cumsum(); return round(float((c - c.cummax()).min()), 1)
base = zoo.trades(d, sa, tr.MAIN)
print("base", tr.stats(base), "DD", dd(base), "R/yr", round(base.R.sum()/23,1))
c = d.Close
# ADX(14) on 1h
h = d[["High","Low","Close"]].resample("1h").agg({"High":"max","Low":"min","Close":"last"}).dropna()
up = h.High.diff(); dn = -h.Low.diff()
pdm = np.where((up>dn)&(up>0),up,0.); ndm = np.where((dn>up)&(dn>0),dn,0.)
trr = pd.concat([h.High-h.Low,(h.High-h.Close.shift()).abs(),(h.Low-h.Close.shift()).abs()],axis=1).max(axis=1)
atr = trr.ewm(alpha=1/14).mean(); pdi = 100*pd.Series(pdm,index=h.index).ewm(alpha=1/14).mean()/atr; ndi=100*pd.Series(ndm,index=h.index).ewm(alpha=1/14).mean()/atr
adx = (100*(pdi-ndi).abs()/(pdi+ndi)).ewm(alpha=1/14).mean()
adx.index = adx.index + pd.Timedelta(hours=1)
adx15 = adx.reindex(d.index, method="ffill").values
rows=[]
for win_d in (3,5,10):
    for q in (8,16,32):
        vr = tr.variance_ratio(c, q=q, win=96*win_d).values
        for thr in (0.9,1.0,1.1):
            t = zoo.trades(d, np.where(vr<=thr, sa, 0), tr.MAIN); s = tr.stats(t)
            rows.append((win_d,q,thr,s["n_year"],s["build"],s["check"],s["t_b"],s["t_c"],s["plus_years"],dd(t),round(t.R.sum()/23,1)))
r = pd.DataFrame(rows, columns=["日","q","境","回/年","作る","確かめ","t作","t確","年","最大下落R","R/年"])
print(r.to_string())
vr = tr.variance_ratio(c).values
for nm, m in (("ADX<20", adx15<20), ("ADX>=20", adx15>=20), ("VR<=1 & ADX<20",(vr<=1)&(adx15<20)), ("VR<=1 & ADX>=20",(vr<=1)&(adx15>=20)), ("VR>1 & ADX<20",(vr>1)&(adx15<20))):
    t = zoo.trades(d, np.where(m, sa, 0), tr.MAIN); s=tr.stats(t)
    print(nm, s["n_year"], s["build"], s["check"], s["t_b"], s["t_c"], s["plus_years"], dd(t), round(t.R.sum()/23,1))
print("corr VR vs ADX", round(pd.Series(vr).rank().corr(pd.Series(adx15).rank()),3))
# last 12 months
for nm, sig in (("A全部", sa), ("A VR<=1", np.where(vr<=1, sa, 0))):
    t = zoo.trades(d, sig, tr.MAIN); t = t[t.entry >= "2025-12-01"]
    print("直近12か月", nm, len(t), round(t.R.mean(),3), round(t.R.sum(),1))
