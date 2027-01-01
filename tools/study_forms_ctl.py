import sys; sys.path[:0]=['.','tools']      # 朝9時の形が、大台・時刻・遅れのどれで決まるか
import numpy as np,pandas as pd,study_forms as F, study_forms_check as K
from fxpred import eurpaper as ep
def run(p,off,step,lag=0,h0=9,far=.25,pipc=None,allb=False):
    q=K.prep(p,'4h',pip=F.E.PAIRS[p][2]); d=q['d']; O,C=d.Open.values,d.Close.values; C1=np.r_[np.nan,C[:-1]]; hh=(d.index+pd.Timedelta('4h')).tz_convert('Asia/Tokyo').hour.values
    a=np.floor((C-off)/step); b=np.floor((C1-off)/step); up=(a>b); dn=(np.ceil((C-off)/step)<np.ceil((C1-off)/step))
    if allb: up,dn=C>C1,C<C1
    s=np.where(up,-1,np.where(dn,1,0)); s[:150]=0; s[hh!=h0]=0; ix=np.flatnonzero(s)
    pc=pd.Series(C).shift().fillna(O[0]); tr=np.maximum(d.High.values,pc)-np.minimum(d.Low.values,pc); A=np.maximum(tr.rolling(14,min_periods=1).mean().values,.03)
    d5=F.base(p); i=d5.index.searchsorted(d.index[ix]+pd.Timedelta(minutes=240+lag)); m=i<len(d5)-2400; px=[d5[k].values.astype(float) for k in('Open','High','Low','Close')]; i,ix=i[m],ix[m]
    # 損1・利2・48本(4時間足)=192時間
    R=[];free=-1;t=[]
    for e0,k in zip(i,ix):
        if e0<free: continue
        e=px[0][e0];g=s[k];r=A[k];H,L=px[1][e0:e0+2304],px[2][e0:e0+2304]
        st=(L<=e-r) if g>0 else (H>=e+r); tp=(H>=e+2*r) if g>0 else (L<=e-2*r); js=int(st.argmax()) if st.any() else 9**9; jt=int(tp.argmax()) if tp.any() else 9**9
        v=-1 if js<=jt and js<9**9 else 2 if jt<9**9 else g*(px[3][min(e0+2303,len(px[3])-1)]-e)/r; free=e0+min(js,jt,2303); R.append(v-F.E.PAIRS[p][2]/100/r); t.append(d5.index[e0])
    return pd.DataFrame({'t':t,'s':0,'R':R})
for p in F.E.PAIRS:
    print('\n',p); 
    for lag in(0,5,15,30,60): print(f'  大台 {lag}分遅れ',K.w(run(p,0,.5,lag)))
    for o in(.1,.2,.25,.3,.4): print(f'  線を {o*100:.0f}銭ずらす',K.w(run(p,o,.5)))
    print('  1円ごとの線だけ',K.w(run(p,0,1.))); print('  抜けに関係なく前の4時間に逆らう',K.w(run(p,0,1,allb=True)))
    for h in(1,5,13,17,21): print(f'  {h}時に確定する足',K.w(run(p,0,.5,h0=h)))
