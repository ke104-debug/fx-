import sys,pickle,glob; sys.path[:0]=['.','tools']      # study_forms.py scan の上位と、偽の相場の最大値
import pandas as pd,numpy as np, study_forms as F
pd.set_option('display.width',260,'display.max_colwidth',60)
fk=[pickle.load(open(f,'rb'))[1] for f in glob.glob(F.DIR+'/r_*.pkl') if not f.endswith('r_0.pkl')]; cnt,r=pickle.load(open(F.DIR+'/r_0.pkl','rb')); print(len(fk),cnt)
ex=list(F.EX); nm=lambda q:f"{q.tf}|{q.form}|{'付く' if q.way>0 else '逆らう'}|{q.sides}|{F.TIME[int(q.t_)]}|{F.CTX[int(q.a)] if q.a>=0 else '-'}|{F.CTX[int(q.b)] if q.b>=0 else '-'}|{ex[int(q.e)][:10]}"
for lab,k in(('場面1つまで',lambda x:x[x.b<0]),('場面2つ',lambda x:x[x.b>=0])):
    m=sorted([k(f).m.max() for f in fk]); print('\n',lab,'偽の最大',np.round(m[-5:],2),'真ん中',round(np.median(m),2)); R=k(r).sort_values('m',ascending=False)
    for th in(3,3.5,4,4.5,5): print('  t>',th,'本物',(R.m>th).sum(),'偽の平均',round(np.mean([(k(f).m>th).sum() for f in fk]),1),'最大',max((k(f).m>th).sum() for f in fk))
    for q in R.head(45 if lab[2]=='1' else 25).itertuples(): print(f"  {q.m:.2f} {nm(q)} n{int(q.n)} {q.R:+.3f} 勝{q.win:.0%} {q.p1:+.2f}/{q.p2:+.2f}/{q.p3:+.2f} 年{q.yr:.0%}")
