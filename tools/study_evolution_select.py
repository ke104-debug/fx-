"""2026-12-30 直近の成績で作戦を入れ替える方式の前進検証 (結果 reports/evolution_study.md)。data/m1 が要る。python tools/study_evolution_select.py"""
import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd, itertools
from fxpred import m1data, explore as ex, flowtiming as ft, macd_live, breakout_live
m=m1data.load(); d=ex.bars(tf="15min",src=m); d=d[d.atr>0]; print(len(d),d.index[0],d.index[-1],flush=True)
O,H,L,C,A=(d[k].values.astype(float) for k in("Open","High","Low","Close","atr"))
A=np.maximum(A,0.05); jh=d.jst_h.values; act=(jh>=10)|(jh<1)
sigs={}
for b,mi in itertools.product((1,2,3,5,8,10,20),(.25,.5,1.)):
    if mi<b: sigs[f"FT{b}_{mi}"]=np.asarray(ft.trendline_signal(d,big=float(b),mid=mi)).astype(np.int64)
mc=macd_live.signals(d); sigs["MC"]=np.asarray(mc["MC"]).astype(np.int64); sigs["MC4"]=np.asarray(mc["MC4"]).astype(np.int64)
sigs["D1"]=np.asarray(breakout_live.signals(d)["D1"]).astype(np.int64)
print(len(sigs),'signals',flush=True)
days=d.index.floor("D"); res={}
for n,s in sigs.items():
    s=s.copy(); s[:2500]=0
    for en,(tr,be) in {"w":(4.,2.),"n":(2.,1.)}.items():
        e,x,sd,R=ex.run(O,H,L,C,A,s,act,1.0,0.0,tr,be,96,0.005,False)
        res[n+en]=pd.Series(np.asarray(R),index=days[np.asarray(x)]).groupby(level=0).agg(["sum","count"])
idx=pd.date_range("2004-03-01","2026-11-24",freq="B",tz="UTC")
S=pd.DataFrame({k:v["sum"].reindex(idx).fillna(0) for k,v in res.items()}); N=pd.DataFrame({k:v["count"].reindex(idx).fillna(0) for k,v in res.items()})
S.to_pickle('/tmp/evo_S.pkl'); N.to_pickle('/tmp/evo_N.pkl')

S=pd.read_pickle('/tmp/evo_S.pkl');N=pd.read_pickle('/tmp/evo_N.pkl')
M=S.resample("MS").sum();idx=S.index;months=M.index
base=["FT3_0.5w","FT5_1.0w"]
def sim(rule):
    W=pd.DataFrame(0.,index=idx,columns=S.columns)
    for t in months:
        past=S.index<t
        w=rule(S[past],N[past]); W.loc[(idx>=t)&(idx<t+pd.offsets.MonthBegin(1)),list(w)]=list(w.values())
    return (W*S).sum(axis=1)
def eq(k): return {c:1/len(k) for c in k} if len(k) else {}
def top(days,k,pool=None):
    def f(s,n):
        if len(s)<260: return eq(base)
        q=s[pool or s.columns].iloc[-days:]; z=q.mean()/q.std(); return eq(list(z.nlargest(k).index))
    return f
def shrink(days,k0,pool=None):  # 全期間の平均へ寄せた直近の成績に比例
    def f(s,n):
        if len(s)<260: return eq(base)
        c=pool or list(s.columns); r=s[c].iloc[-days:].sum(); nn=n[c].iloc[-days:].sum(); lm=s[c].sum()/n[c].sum()
        p=((r+k0*lm)/(nn+k0)).clip(lower=0); return (p/p.sum()).to_dict() if p.sum()>0 else {}
    return f
def demote(days,thr,mode,pool=base):
    def f(s,n):
        if len(s)<260: return eq(pool)
        q=s[pool].iloc[-days:]; t=q.mean()/q.std()*np.sqrt(len(q)); return {c:(1 if t[c]>thr else mode)/len(pool) for c in pool}
    return f
R={"固定 A+B (今)":sim(lambda s,n:eq(base)),"固定 全候補の平均":S.mean(axis=1)}
for D in(63,126,250,750):
    R[f"直近{D}日の1位"]=sim(top(D,1)); R[f"直近{D}日の上位5"]=sim(top(D,5)); R[f"直近{D}日+長期へ寄せる"]=sim(shrink(D,200))
R["全履歴の上位5"]=sim(top(100000,5)); R["全履歴の上位3"]=sim(top(100000,3))
for D,th in((63,-1),(126,-1),(250,-1),(250,-1.5)): R[f"A+B 不調で停止 {D}日 t<{th}"]=sim(demote(D,th,0)); R[f"A+B 不調で半分 {D}日 t<{th}"]=sim(demote(D,th,.5))
def st(x):
    e=x.cumsum();return f"{x.mean()*1000:6.0f} t{x.mean()/x.std()*np.sqrt(len(x)):5.2f} dd{(e-e.cummax()).min():6.0f}"
print("1日の平均(R/1000) t 最大下落R | -2015 | 2016-2021 | 2022-")
for k,x in R.items():
    x=x["2005-03":]; print(f"{k:28s}",st(x[:"2015"]),'|',st(x["2016":"2021"]),'|',st(x["2022":]))
print(S[["FT3_0.5w","FT5_1.0w","MCw","MC4w","D1w"]]["2005-03":].apply(lambda x:pd.Series([st(x[:"2015"]),st(x["2016":"2021"]),st(x["2022":])])).T.to_string())
