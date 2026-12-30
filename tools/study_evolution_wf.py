"""その2 (毎年、過去だけで選んで翌年で確かめる)。study_evolution_select.py と study_evolution_ga.py の後に動かす"""
import numpy as np,pandas as pd
P=pd.read_pickle('/tmp/evo_P.pkl').astype(float); S=pd.read_pickle('/tmp/evo_S.pkl'); base=S[["FT3_0.5w","FT5_1.0w"]].mean(axis=1)
idx=P.index; X=P.values; b=base.values; n=X.shape[1]
def greedy(tr,k,seed):   # 今のチームに足して(平均/標準偏差)が最も上がるものを順に足す
    team=[b[tr]] if seed else []; cols=[]
    x=X[tr]
    for _ in range(k):
        cur=np.sum(team,axis=0) if team else 0; m=len(team)+1
        T=(x+(cur[:,None] if m>1 else 0))/m; z=T.mean(0)/T.std(0); z[cols]=-9; j=int(z.argmax())
        if team and z[j]<=cur.mean()/cur.std(): break
        cols.append(j); team.append(x[:,j])
    return cols
def run(name,f):
    out=np.zeros(len(idx))
    for y in range(2010,2027):
        tr=np.asarray(idx.year<y); te=np.asarray(idx.year==y); out[te]=f(tr,te)
    return pd.Series(out,index=idx)["2010":]
z=lambda tr:X[tr].mean(0)/X[tr].std(0)
R={"今の A+B":base["2010":],
 "総当たり1位":run("",lambda tr,te:X[te][:,z(tr).argmax()]),
 "上位10":run("",lambda tr,te:X[te][:,np.argsort(-z(tr))[:10]].mean(1)),
 "上位50":run("",lambda tr,te:X[te][:,np.argsort(-z(tr))[:50]].mean(1)),
 "組み合わせ進化 5体":run("",lambda tr,te:X[te][:,greedy(tr,5,False)].mean(1)),
 "組み合わせ進化 10体":run("",lambda tr,te:X[te][:,greedy(tr,10,False)].mean(1)),
 "A+B に進化3体を足す":run("",lambda tr,te:(b[te]+X[te][:,(c:=greedy(tr,3,True))].sum(1))/(1+len(c))),
 "A+B に進化6体を足す":run("",lambda tr,te:(b[te]+X[te][:,(c:=greedy(tr,6,True))].sum(1))/(1+len(c))),
 "全個体の平均":pd.Series(X.mean(1),index=idx)["2010":]}
def st(x):
    e=x.cumsum(); dd=(e-e.cummax()).min(); return f"{x.mean()*1000:5.0f} t{x.mean()/x.std()*len(x)**.5:5.2f} dd{dd:6.0f} 年/dd{x.mean()*260/-dd:5.2f}"
for k,x in R.items(): print(f"{k:22s} 2010-15",st(x[:"2015"]),"| 16-21",st(x["2016":"2021"]),"| 22-",st(x["2022":]),"| 全",st(x))
diff=lambda k:(R[k]/R[k].std()-R["今の A+B"]/R["今の A+B"].std())
for k in R:
    if k!="今の A+B": q=diff(k); g=q.groupby(q.index.year).sum(); print("同じ振れ幅での差",k,"t",round(q.mean()/q.std()*len(q)**.5,2),"勝った年",int((g>0).sum()),"/",len(g))
