"""2026-12-30 相場の状態ごとの切り替えと、でたらめな状態との比較。study_evolution_select.py と study_evolution_ga.py の後に動かす"""
import sys; sys.path.insert(0,'.')
import numpy as np,pandas as pd
from fxpred import m1data
S=pd.read_pickle('/tmp/evo_S.pkl');P=pd.read_pickle('/tmp/evo_P.pkl').astype(float)
b=S[["FT3_0.5w","FT5_1.0w"]].mean(axis=1).values; idx=P.index; X=P.values
c=m1data.resample(m1data.load(),"1D").Close; c=c[c.index.dayofweek<5].reindex(idx).ffill(); rt=c.pct_change()
def states(kind):
    v=rt.rolling(10).std().shift(); vr=v.rolling(500,min_periods=100).rank(pct=True).fillna(.5)
    t=lambda n:((c.pct_change(n).abs()/(rt.rolling(n).std()*n**.5)).shift().fillna(0)>1).astype(int)
    return np.asarray({"値動き3×向き20日":np.digitize(vr,[1/3,2/3])*2+t(20),"値動き2×向き20日":np.digitize(vr,[.5])*2+t(20),"値動き3だけ":np.digitize(vr,[1/3,2/3]),"向き20日だけ":t(20),"値動き3×向き10日":np.digitize(vr,[1/3,2/3])*2+t(10),
      "でたらめな状態":pd.Series(np.repeat(np.random.default_rng(5).integers(0,6,len(idx)//5+1),5)[:len(idx)],index=idx)}[kind]).astype(int)
z=lambda M:M.mean(0)/(M.std(0)+1e-9)
months=pd.date_range("2008-01-01","2026-11-01",freq="MS",tz="UTC")
def team(rg,yrs,k,shr=0.):
    o=np.zeros(len(idx))
    for t in months:
        te=np.flatnonzero((idx>=t)&(idx<t+pd.offsets.MonthBegin(1))); a=np.asarray((idx<t)&(idx>=t-pd.DateOffset(years=yrs))); al=z(X[a])
        if rg is None: o[te]=X[te][:,np.argsort(-al)[:k]].mean(1); continue
        for r in np.unique(rg[te]):
            m=X[a&(rg==r)]; s=z(m) if len(m)>60 else al; d=te[rg[te]==r]; o[d]=X[d][:,np.argsort(-(s*(1-shr)+al*shr))[:k]].mean(1)
    return o
on=idx>=months[0]; B=b[on]/b[on].std(); yr=idx[on].year
def line(n,o,ref=None):
    x=o[on]/o[on].std(); e=np.cumsum(x); seg=[(yr<2016),(yr>=2016)&(yr<2022),yr>=2022]
    q=x-(B if ref is None else ref[on]/ref[on].std()); g=pd.Series(q).groupby(yr).sum()
    print(f"{n:32s} t "+" ".join(f"{x[s].mean()*s.sum()**.5:5.2f}" for s in seg)+f" 全{x.mean()*len(x)**.5:5.2f} 下落{(e-np.maximum.accumulate(e)).min():6.0f} 比べた差t{q.mean()/q.std()*len(q)**.5:5.2f} 勝った年{(g>0).sum()}/{len(g)}",flush=True)
line("今の A+B",b); mix=lambda o:b/b[on].std()+o/o[on].std()
for y in(3,5):
  for k in(20,50,150):
    base=team(None,y,k); line(f"{y}年 {k}体 状態なし",base)
    for s in(["値動き3×向き20日","値動き2×向き20日","値動き3だけ","向き20日だけ","値動き3×向き10日","でたらめな状態"] if k==50 else ["値動き3×向き20日"]):
        o=team(states(s),y,k); line(f"  {s} (対 状態なし)",o,base)
        if k==50: line(f"  {s}+A+B (対 A+B)",mix(o))
    if k==50: line("  状態なし+A+B (対 A+B)",mix(base))
