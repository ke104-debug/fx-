import sys; sys.path.insert(0,'.'); sys.path.insert(0,'tools')
import numpy as np,pandas as pd,study_goal22 as g
T=g.T
T["R"]=T.R-np.where(T.k=="F買い",.7/15,np.where(T.k=="F売り",.4/15,0))   # 実際の買値・売値で足りなかった費用
def run(ab,fr,cut=1.,cap=25.):
    a=T.k.isin(["A部","B部"]); risk=np.minimum(np.where(a,ab/100,fr/100),np.where(a,cap/3,cap)*T.stop)
    return ((T.R-(1-cut)*T.groupby("k").R.transform("mean"))*risk).groupby(T.day).sum().reindex(g.days).fillna(0)
sh=lambda s:s.mean()/s.std()*261**.5; print("実際の費用で F のシャープ比",round(sh(run(0,.5)),2),"24〜",round(sh(run(0,.5)["2024":]),2))
for c in(1.,.6):
    print("力",c)
    for ab,fr in((.364,.243),(.182,.243),(.182,.5),(.182,1),(.364,2.4)): g.rep(f"A・B {ab}% F {fr}%",run(ab,fr,c))
s=run(.182,.5); w=pd.Series({y:sh(s[str(y)])-sh(run(.364,.243)[str(y)]) for y in range(2005,2027)}); print("シャープ比が今より良い年",(w>0).sum(),"/",len(w)); print("全体のシャープ比 今",round(sh(run(.364,.243)),2),"見直し",round(sh(s),2))
