"""2026-12-30 毎週選び直すチームの前進検証 (reports/evolution_study.md)。data/m1 が要る。python tools/study_evolution_team.py"""
import sys; sys.path.insert(0,'.')
import numpy as np,pandas as pd,itertools
from concurrent.futures import ProcessPoolExecutor
from fxpred import m1data,evolve as ev
raw=m1data.resample(m1data.load(),"15min"); d=ev.prepare(raw)
idx=pd.date_range("2004-03-01","2026-11-24",freq="B",tz="UTC")
def pool(n=2000):
    r=np.random.default_rng(20261230); out={}
    while len(out)<n:
        g=ev.rand(r); out.setdefault(ev.key(g),g)
    return list(out.values())
def work(gs):
    c={}; o=[]
    for g in gs:
        t=ev.trades(d,g,c); o.append((d.index.get_indexer(t.time_utc).astype(np.int32),d.index.get_indexer(t.exit_utc).astype(np.int32),t.side.values.astype(np.int8),t.R.values.astype(np.float32),ev.daily(t,idx).astype(np.float32)))
    return o
if __name__=="__main__":
    G=sorted(pool(),key=lambda g:(g["fam"],repr((g["big"],g["mid"],g["w"],g["maxd"])) if g["fam"]=="FT" else ""))
    with ProcessPoolExecutor(2) as p: T=[t for o in p.map(work,[G[i:i+25] for i in range(0,len(G),25)]) for t in o]
    X=np.array([t[4] for t in T]).T.astype(float); AB=work(list(ev.BENCH.values())); b=sum(t[4] for t in AB).astype(float)
    wk=pd.date_range("2008-01-04","2026-11-20",freq="W-FRI",tz="UTC"); net=np.zeros(len(d),np.float32); tm={}
    c1=np.vstack([np.zeros(X.shape[1]),X.cumsum(0)]); c2=np.vstack([np.zeros(X.shape[1]),(X**2).cumsum(0)]); di=d.index
    for yrs in(1,3,5,99):
        o=np.zeros(len(idx)); turn=[]; prev=set()
        for w in wk:
            i=idx.searchsorted(w); j=max(0,i-yrs*261); n=i-j; m=(c1[i]-c1[j])/n; s=np.sqrt((c2[i]-c2[j])/n-m*m)+1e-9; k=np.argsort(-(m/s))[:50]
            k2=min(len(idx),i+5); o[i:k2]=X[i:k2][:,k].mean(1); turn.append(len(set(k)-prev)); prev=set(k)
            if yrs==5:
                a,z=di.searchsorted(w),di.searchsorted(w+pd.Timedelta(days=7)); q=np.zeros(z-a+1,np.float32)
                for g in k:
                    e,x,sd,R,_=T[g]; lo=np.searchsorted(x,a); hi=np.searchsorted(e,z)
                    for u in range(lo,hi): q[max(e[u]+1,a)-a if e[u]+1<z else -1]+=sd[u]; q[min(x[u],z)-a]-=sd[u]
                net[a:z]=np.cumsum(q[:-1])/50
        tm[yrs]=o; on=idx>=wk[0]; sg=[idx<"2016",(idx>="2016")&(idx<"2022"),idx>="2022"]
        B=b/b[on].std(); x=o/o[on].std(); yr=idx[on].year
        for nm,y in((f"チーム 過去{yrs}年",x),(f"  +A+B",x+B)):
            y=y/y[on].std(); e=np.cumsum(y[on]); f=y[on]-B[on]; g=pd.Series(f).groupby(yr).sum()
            print(f"{nm:18s}",*(f"{y[on&s].mean()*(on&s).sum()**.5:5.2f}" for s in sg),f"全{y[on].mean()*on.sum()**.5:5.2f} 下落{(e-np.maximum.accumulate(e)).min():4.0f} 差t{f.mean()/f.std()*len(f)**.5:5.2f} 勝{(g>0).sum()}/{len(g)} 入替{np.mean(turn[1:]):.1f}体/週",flush=True)
    y=B; e=np.cumsum(y[on]); print("今のA+B",*(f"{y[on&s].mean()*(on&s).sum()**.5:5.2f}" for s in sg),f"全{y[on].mean()*on.sum()**.5:5.2f} 下落{(e-np.maximum.accumulate(e)).min():4.0f}")
    print("-- A・B の合図を、その時のチームの賛成度で分ける")
    for nm,(e,x,sd,R,_) in zip("AB",AB):
        ok=di[e]>=wk[0]; v=net[e]*sd; Y=di[e].year.values
        for lo,hi in((-9,0),(0,.05),(.05,.15),(.15,.3),(.3,9)):
            q=ok&(v>=lo)&(v<hi); print(nm,f"賛成 {lo:g}〜{hi:g}",f"{q.sum()}回",*(f"{R[q&s].mean():+.3f}" for s in(Y<2016,(Y>=2016)&(Y<2022),Y>=2022)))
