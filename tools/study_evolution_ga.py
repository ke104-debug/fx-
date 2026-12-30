"""2026-12-30 作戦の部品の組み替えと選抜の前進検証・その1 (2196通りの1日ごとの成績を作る)。次に study_evolution_wf.py"""
import sys,time; sys.path.insert(0,'.')
import numpy as np,pandas as pd,itertools
from concurrent.futures import ProcessPoolExecutor
from fxpred import m1data,explore as ex,flowtiming as ft,macd_live,breakout_live
d=ex.bars(tf="15min",src=m1data.load()); d=d[d.atr>0]
O,H,L,C,A0=(d[k].values.astype(float) for k in("Open","High","Low","Close","atr")); A=np.maximum(A0,.05)
jh=d.jst_h.values; days=d.index.floor("D"); adx=d.adx.values; idx=pd.date_range("2004-03-01","2026-11-24",freq="B",tz="UTC")
keys=[("FT",b,m,w,x) for b in(1.5,2,3,4,5,7,10,20) for m in(.25,.5,1.) for w in(2,3,4) for x in(30,60)]+[("MC",),("MC4",),("D1",)]
HR={"10-25":(jh>=10)|(jh<1),"15-25":(jh>=15)|(jh<1),"10-20":(jh>=10)&(jh<20),"8-27":(jh>=8)|(jh<3)}
def sig(k):
    if k[0]=="FT": s=ft.trendline_signal(d,w=k[3],maxd=k[4],big=float(k[1]),mid=k[2])
    elif k[0]=="D1": s=breakout_live.signals(d)["D1"]
    else: s=macd_live.signals(d)[k[0]]
    s=np.asarray(s).astype(np.int64).copy(); s[:2500]=0; return s
def work(a):
    k,gs=a; s=sig(k); out={}
    for g in gs:
        sl,tr,be,ho,hr,rg=g; al=HR[hr]&{"all":np.ones(len(O),bool),"strong":adx>=20,"weak":adx<20}[rg]
        e,x,sd,R=ex.run(O,H,L,C,A,s,al,sl,0.,tr,be,ho,.005,False)
        out[k+g]=pd.Series(np.asarray(R),index=days[np.asarray(x)]).groupby(level=0).sum().reindex(idx).fillna(0).values.astype(np.float32)
    return out
if __name__=="__main__":
    t=time.time(); rng=np.random.default_rng(7)
    G=list(itertools.product((.75,1.,1.5,2.),(2.,3.,4.,6.),(0.,1.,2.),(48,96,192),HR,("all","strong","weak")))
    jobs=[(k,[G[i] for i in rng.choice(len(G),14 if k[0]=="FT" else 60,replace=False)]) for k in keys]
    r={}
    with ProcessPoolExecutor() as p:
        for o in p.map(work,jobs): r.update(o)
    P=pd.DataFrame({str(k):v for k,v in r.items()},index=idx); P.to_pickle("/tmp/evo_P.pkl"); print(P.shape,round(time.time()-t),"s")
