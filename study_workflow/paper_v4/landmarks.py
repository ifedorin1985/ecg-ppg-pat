"""Post hoc PAT availability and head-to-head comparisons on the original Barcelona test."""
from pathlib import Path
import json,hashlib
import pandas as pd
import numpy as np
from scipy.signal import find_peaks,sosfiltfilt,butter
D=Path(__file__).resolve().parent
B=D.parent/'validation3'
G=[0,-50,50,-100,100,-200,200,-400,400]
def bp(a,b):return butter(3,[a,b],fs=500,btype='bandpass',output='sos')
E,P=bp(5,25),bp(.5,8)
key=pd.read_csv(B/'local_bcn.csv')
idx=np.flatnonzero(key.timing)
d=key.iloc[idx].reset_index(drop=True)
assert len(d)==1474 and d.subject.nunique()==98
Y=d.up.to_numpy()*2-1
units=d.subject.to_numpy()
tags=['original']+list(map(str,G))
mth=['relative','res_relative','analytic']
def logits(k):
    res=[]
    for seed in ([0] if k=='analytic' else [71,117,208]):
        with np.load(B/'scores'/f'bcn_{k}_{seed}.npz') as q:
            res.append(np.array([q[t][idx] for t in tags],dtype=float).T)
    return np.mean(res,axis=0)
signed={k:np.sign(logits(k)) for k in mth}
def slopes(p):
    x=sosfiltfilt(P,p.astype(float))
    lo,hi=np.quantile(x,[.05,.95])
    return (x-np.median(x))/(hi-lo)
def beats(z):
    sign=1 if np.quantile(z,.99)>-np.quantile(z,.01) else -1
    r=find_peaks(sign*z,distance=150,prominence=max(.05,np.quantile(sign*z,.98)*.45))[0]
    if len(r)<6:return None
    return r,int(min(100,.42*np.median(np.diff(r))))
def locate(rh,dv,threshold,center,vv):
    if rh is None:return np.nan
    r,half=rh
    v=[]
    for i in r:
        l=i+center-half;b=i+center+half
        if l<0 or b>len(dv):continue
        k=l+np.argmax(dv[l:b])
        if k<=l+2 or k>=b-3 or dv[k]<threshold or k<80:continue
        foot=k-(vv[k]-vv[k-80:k].min())/dv[k]
        v.append([2*(k-i),2*(foot-i)])
    if len(v)<6:return np.nan
    v=np.asarray(v)
    med=np.median(v,axis=0)
    return med[0] if np.median(abs(v-med),axis=0).max()<=20 else np.nan
def get_windows():
    e=[];p=[]
    for sid,rows in key.groupby('subject',sort=False):
        with np.load(B/'cache'/f'{sid}.npz') as f:
            assert len(rows)==len(f['e'])
            assert (rows.up.to_numpy()==(f['delta'][:,0]>0)).all()
            e.extend(f['e'][rows.timing.values]);p.extend(f['p'][rows.timing.values])
    return np.asarray(e),np.asarray(p)
def evaluate():
    e,p=get_windows()
    out=np.empty((len(d),2,10,2))
    for i in range(len(d)):
        for w in (0,1):
            z=sosfiltfilt(E,e[i,w].astype(float))
            v=slopes(p[i,w])
            for j,m in enumerate([None]+G):
                a=0 if m is None else 500-m//2
                u=z if m is None else z[a:a+4000]
                assert len(u)==(5000 if m is None else 4000)
                vv=v if m is None else v[500:4500]
                dv=np.gradient(vv);thr=.45*np.quantile(dv,.975)
                rh=beats(u)
                for l,center in enumerate((245,355)):
                    out[i,w,j,l]=locate(rh,dv,thr,center,vv)
        if (i+1)%350==0:print(i+1,flush=True)
    return out
file=D/'tmp'/'patient_landmarks.npy'
if not file.exists():
    raw=evaluate()
    np.save(file,raw)
else:raw=np.load(file)
dp=raw[:,1]-raw[:,0]
np.testing.assert_array_equal(dp[:,0,0],d.dpat.values)
print('All original target PATs verified',flush=True)
rng=np.random.default_rng(211)
rows=[];gaps=[]
def run(ref,j,cond,sel):
    pat=-np.sign(dp[:,:,j][:,sel])
    for valid in (True,False):
        incl=(np.isfinite(pat)==valid)
        if not incl.any():continue
        subarr=np.repeat(units[:,None],incl.shape[1],axis=1)[incl]
        n,ids=np.unique(subarr,return_inverse=True)
        cnt=np.bincount(ids)
        def macro(v):return np.bincount(ids,weights=v[incl])/cnt
        pop=incl.mean(1)
        info=dict(center_ms=ref,condition=cond,subset='available' if valid else 'missing',units=len(n),pairs=int(np.any(incl,axis=1).sum()),comparisons=int(incl.sum()),total=incl.size,share=100*pd.Series(pop).groupby(units).mean().mean())
        stats=info.copy()
        all_sign={k:v[:,sel] for k,v in signed.items()}
        if valid:all_sign['pat']=pat
        vals={}
        for k,s in all_sign.items():
            vals[k]=macro(50+50*s*Y[:,None])
            stats[k]=vals[k].mean()
            stats[k+'_tie']=100*macro(s==0).mean()
        rows.append(stats)
        sample=rng.integers(0,len(n),size=(20000,len(n)))
        for k in ['relative','res_relative','analytic']:
            for b in (['pat','analytic'] if valid else ['analytic']):
                if k==b:continue
                a=vals[k]-vals[b]
                low,hi=np.quantile(a[sample].mean(axis=1),[.025,.975])
                gaps.append(dict(**info,first=k,second=b,delta=a.mean(),lo=low,hi=hi))
for j,ref in enumerate([490,710]):
    for cond,sel in [('original',[0]),('clean',[1]),('grid',list(range(1,10)))]:
        run(ref,j,cond,sel)
result=pd.DataFrame(rows)
original=result[(result.condition=='original')&(result.center_ms==490)].iloc[0]
assert abs(original.pat-71.249865)<1e-5 and original.comparisons==1474
gaps=pd.DataFrame(gaps)
result.to_csv(D/'artwork'/'results'/'landmarks.csv',index=False,float_format='%.6f')
gaps.to_csv(D/'artwork'/'results'/'landmark_contrasts.csv',index=False,float_format='%.6f')
print(result.iloc[:,:].round(2).to_string(index=False))
print(gaps[(gaps.condition=='grid')&(gaps['first']=='res_relative')][['center_ms','subset','first','second','delta','lo','hi']].round(2))

