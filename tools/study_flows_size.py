import sys; sys.path.insert(0,'.'); sys.path.insert(0,'tools')
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): import study_flows2 as f
import pandas as pd,numpy as np
G,pre,q=f.G,f.pre,f.q
b=f.R(G,1,(8,0),(9,55)); s=f.R(G,-1,(9,55),(12,0)); sb=pre.reindex(b.index).astype(bool); ss=q.reindex(s.index).astype(bool)
for n,x,k in(("買い",b,sb),("売り",s,ss)): print(n,"強い日",k.sum(),f"年{k.sum()/22.9:.1f}回",round(x[k].mean(),3),[round(x[k][m(x[k].index.year)].mean(),2) for m in(lambda y:y<2016,lambda y:(y>=2016)&(y<2024),lambda y:y>=2024)],f"勝率{(x[k]>0).mean():.0%}","ふつう",round(x[~k].mean(),3),f"勝率{(x[~k]>0).mean():.0%}")
def rep(n,wb,ws,p=.243):
    t=pd.concat([b*np.where(sb,wb[1],wb[0]),s*np.where(ss,ws[1],ws[0])]).groupby(level=0).sum()*p; e=t.cumsum(); g=t.groupby(t.index.year).sum()
    print(f"{n:28s} 年{t.sum()/22.9:+.1f}% 〜15 {t[t.index.year<2016].sum()/12:+.1f} 16〜23 {t[(t.index.year>=2016)&(t.index.year<2024)].sum()/8:+.1f} 24〜 {t[t.index.year>=2024].sum()/2.9:+.1f} 最大下落{(e-e.cummax()).min():.1f}% 1日の最悪{t.min():.2f}% 赤字の年{(g<0).sum()}/{len(g)}")
rep("今",(1,1),(1,1)); rep("強い日だけ2倍",(1,2),(1,2)); rep("全部1.5倍",(1.5,1.5),(1.5,1.5)); rep("全部1.5倍+強い日さらに2倍",(1.5,3),(1.5,3))
d=f.D[(f.D.month==12)&f.q.values.astype(bool)]; x=s.reindex([i for i in d if i in s.index]); print("12月末の五十日の売り",len(x),round(x.mean(),2),f"勝率{(x>0).mean():.0%}")
