"""年1000%を検証の上で出せるか (2026-12-10 利用者『検証でも年1000%を達成できるようにしといて。実装するかは別として議論して判断』)。
組織A・B・C の23年の取引 (tools/study_regime_split.py が /tmp/regime_split.pkl に出す) を、6時間以内の重なりを除いて並べ、1回の張りを変えて複利で回す。1日 -3R で新規停止"""
import pandas as pd, numpy as np
t=pd.read_pickle('/tmp/regime_split.pkl')
t=t[t.key.isin(['TL','TLB','MC'])].sort_values('time').reset_index(drop=True)
# side unknown in pickle -> approximate dedupe: keep at most one kept trade per 6h window across keys
kept=[];last=None
for r in t.itertuples():
    if last is None or (r.time-last)>=pd.Timedelta(hours=6):
        kept.append(r.Index); last=r.time
s=t.loc[kept].reset_index(drop=True)
s['day']=s.time.dt.normalize()
print("取引", len(s), "1日", round(len(s)/s.day.nunique(),2), "平均R", round(s.R.mean(),3), "R/日", round(s.R.sum()/s.day.nunique(),3))
def run(f, cap=None):
    eq=1.0; peak=1.0; mdd=0; yr={}; dayR={}
    for r in s.itertuples():
        d=r.day
        if dayR.get(d,0)<=-3: continue
        ff=min(f,cap) if cap else f
        eq*= (1+ff*r.R); eq=max(eq,1e-9)
        dayR[d]=dayR.get(d,0)+r.R
        peak=max(peak,eq); mdd=max(mdd,1-eq/peak)
        yr.setdefault(r.time.year,[None,None])
        if yr[r.time.year][0] is None: yr[r.time.year][0]=eq/(1+ff*r.R)
        yr[r.time.year][1]=eq
    rets={y:v[1]/v[0]-1 for y,v in yr.items()}
    yrs=len(rets); cagr=eq**(1/23)-1
    return cagr, mdd, np.median(list(rets.values())), min(rets.values()), sum(v>=10 for v in rets.values()), yrs
print("1回の張り | 年率(23年の幾何平均) | 最大下落 | 年の中央 | 最悪の年 | 1000%を超えた年")
for f in (0.003,0.005,0.01,0.02,0.03,0.05,0.08,0.12):
    c,m,md,w,n,y=run(f)
    print(f"{f:.1%} | {c:+.0%} | {m:.0%} | {md:+.0%} | {w:+.0%} | {n}/{y}")
print("--- 25倍の上限 (1回 約1.8%まで)")
for f in (0.05,0.12):
    c,m,md,w,n,y=run(f,0.018); print(f"{f:.1%}→1.8% | {c:+.0%} | {m:.0%} | {md:+.0%} | {w:+.0%} | {n}/{y}")
