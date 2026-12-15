"""Recover the exact pairs. Only derived joint audit files in this directory."""
from pathlib import Path
import sys,os,ast,re,json,hashlib
from collections import defaultdict
from zipfile import ZipFile
import numpy as np,pandas as pd
from scipy.signal import find_peaks,sosfiltfilt,butter,resample_poly
D=Path(__file__).resolve().parent
P=D.parent
T=D/'tmp'
A=P/'analysis'/'outputs'
M=P/'mover'/'final'
B=P/'validation3'
R=P/'analysis'/'work'/'collisions'/'direction'/'relation'
V=P/'temporal_v2'
G=[0,-50,50,-100,100,-200,200,-400,400]
tags=['original']+list(map(str,G))
centers={'MIMIC':290,'Queensland':530,'EPIC':330,'SIS':330,'Barcelona':490,'VitalDB':710}
def bp(a,b):return butter(3,[a,b],fs=500,btype='bandpass',output='sos')
E,F,L=bp(5,25),bp(.7,40),bp(.5,8)
def funcs(file,names,scope):
    tree=ast.parse(file.read_text(encoding='utf-8-sig'))
    tree.body=[q for q in tree.body if isinstance(q,ast.FunctionDef) and q.name in names]
    assert len(tree.body)==len(names)
    dst=dict(scope)
    exec(compile(tree,str(file),'exec'),dst)
    return dst
pat=funcs(P/'paper_v4'/'landmarks.py',['slopes','beats','locate'],dict(np=np,P=L,sosfiltfilt=sosfiltfilt,find_peaks=find_peaks))
def keys(src):
    if src=='bcn':return pd.read_csv(B/'local_bcn.csv')
    if src=='mover':
        df=pd.read_csv(M/'pairs.csv').rename(columns={'source':'dataset','unit':'subject'})
        assert len(df)==551
        return df
    df=pd.read_csv(A/'direction_eligibility.csv')
    if src=='vital':
        q=df[df.dataset=='VitalDB'].copy()
        assert len(q)==959 and q.subject.nunique()==183 and q.valid_t.all()
    else:
        old=pd.read_csv(A/'relation_logits.csv')
        q=df[df.dataset!='VitalDB'].copy()
        assert len(q)==1033 and (~q.valid_t).sum()==1
        pd.testing.assert_frame_equal(q.loc[q.valid_t,old.columns.intersection(q.columns)].reset_index(drop=True),old[old.columns.intersection(q.columns)].reset_index(drop=True),check_dtype=False)
        q=pd.concat([q[q.valid_t],q[~q.valid_t]],ignore_index=True)
        assert q.iloc[-1].dataset=='MIMIC'
    return q.rename(columns={'valid_t':'timing'}).reset_index(drop=True)
def normalized(e,p):
    x=[]
    for s,f in [(e,F),(p,L)]:
        v=resample_poly(sosfiltfilt(f,s.astype(float),axis=-1),1,5,axis=-1)
        v=(v-v.mean(-1,keepdims=True))/v.std(-1,keepdims=True).clip(1e-8)
        x.append(v.clip(-6,6))
    return np.stack(x,axis=2).astype('f')
def recover(src,d):
    if src=='bcn':
        stack=[]
        for sid,q in d.groupby('subject',sort=False):
            with np.load(B/'cache'/f'{int(sid)}.npz') as ar:
                assert (q.up.to_numpy()==(ar['delta'][:,0]>0)).all()
                stack.append((ar['e'],ar['p']))
        e,p=[np.concatenate(arr) for arr in zip(*stack)]
        np.testing.assert_array_equal(normalized(e,p),np.load(B/'local_bcn.npy'))
        return e,p
    if src=='mover':
        e=np.full((len(d),2,5000),np.nan)
        p=e.copy()
        units=defaultdict(list)
        for s in ['e1','e2','e3','sis']:
            for line in (M/(s+'.index')).read_text().splitlines():
                r=json.loads(line)
                if r.get('case'):units[('SIS' if s=='sis' else 'EPIC',r['case'])].append(r)
        for num,((name,key),rows) in enumerate(sorted(units.items()),1):
            sub=d[d.subject==num]
            if sub.empty:continue
            assert (sub.dataset==name).all()
            start=min(r['start'] for r in rows if 'raw' in r)
            end=start
            targets={stamp:(i,w) for i,r in sub.iterrows() for w,stamp in enumerate([r.A_sec,r.B_sec])}
            assert len(targets)==2*len(sub)
            for r in sorted((r for r in rows if r.get('start',-np.inf)>=start),key=lambda row:row['start']):
                if r['start']>=start+7200 or r['start']>end+120:break
                end=max(end,r['end']+1)
                if 'raw' not in r:continue
                with np.load(M/'windows'/r['raw']) as h,np.load(M/'decoded'/r['raw']) as dy:
                    idx=h['idx']
                    if not len(idx):continue
                    first=np.r_[0,np.cumsum(dy['h'])[:-1]]
                    pos=np.searchsorted(first,idx);assert np.array_equal(first[pos],idx)
                    stamps=dy['dt'][pos]-start
                    hits=[(k,s) for k,s in zip(idx,stamps) if s in targets]
                    if not hits:continue
                    raw=dy['y']
                    for k,s in hits:
                        i,w=targets.pop(s)
                        y=raw[k:k+1000]
                        e[i,w],p[i,w]=[np.interp(np.arange(5000)*(len(v)/5000),np.arange(len(v)),v) for v in (y[:,:3].reshape(-1),y[:,3])]
            assert not targets
        assert np.isfinite(e).all() and np.isfinite(p).all()
        np.testing.assert_array_equal(normalized(e,p),np.load(V/'local_mover.npy'))
        return e,p
    root=Path(os.environ['ORIGINAL_SIGNAL_DIR'])
    import wfdb
    mm=funcs(A/'mimic_original_fetch.py',['physical_channels'],dict(np=np,wfdb=wfdb))
    mr=funcs(A/'mimic_dense_centers.py',['load_signals'],dict(np=np,wfdb=wfdb,DEST=root/'mimic_original',physical_channels=mm['physical_channels']))['load_signals']
    qr=funcs(A/'uq_transfer.py',['read'],dict(np=np,pd=pd,ZipFile=ZipFile,D=root/'queensland',re=re))['read']
    e=np.empty((len(d),2,5000),dtype=float);p=e.copy()
    for (name,c),q in d.groupby(['dataset','case']):
        if name=='MIMIC':a,b,_=mr(c)
        elif name=='Queensland':a,b,_=qr(c)
        else:
            assert name=='VitalDB'
            if (root/'seq_vital'/f'{c}_p.npy').exists():
                a,b=[np.load(root/'seq_vital'/f'{c}_{k}.npy',mmap_mode='r') for k in 'ep']
            else:
                with np.load(root/'vital_arrays'/f'{c}_{int(q.subject.iloc[0])}.npz') as t:a,b=t['e'],t['p']
        ix=q[['start','end']].values[...,None]*500+np.arange(5000)
        e[q.index]=a[ix];p[q.index]=b[ix]
        y=normalized(e[q.index],p[q.index])
        ok=q.timing.values
        with np.load(R/f'{name}_{c}.npz') as f:
            times=q.loc[ok,['start','end']].values
            ii=np.searchsorted(f['t'],times)
            assert np.array_equal(f['t'][ii],times)
            np.testing.assert_array_equal(y[ok],f['x'][ii])
        if (~ok).any():np.save(T/'extra_input.npy',y[~ok])
    return e,p
def measure(e,p,center):
    a=np.full((2,10,2),np.nan)
    for w in [0,1]:
        z=sosfiltfilt(E,e[w].astype(float))
        v=pat['slopes'](p[w])
        for j,k in enumerate([None]+G):
            u=z if k is None else z[500-k//2:4500-k//2]
            vv=v if k is None else v[500:4500]
            assert len(u)==len(vv)
            dv=np.gradient(vv);thr=.45*np.quantile(dv,.975)
            r=pat['beats'](u)
            a[w,j,0]=pat['locate'](r,dv,thr,center//2,vv)
            a[w,j,1]=a[w,j,0] if center==710 else pat['locate'](r,dv,thr,355,vv)
    return a
def run(src):
    d=keys(src)
    e,p=recover(src,d)
    print(src,'inputs verified',len(d),flush=True)
    a=np.full((len(d),2,10,2),np.nan)
    for i,r in enumerate(d.itertuples()):
        a[i]=measure(e[i],p[i],centers[r.dataset])
        if i%400==399:print(src,i+1,flush=True)
    dp=a[:,1]-a[:,0]
    np.testing.assert_array_equal(dp[:,0,0],d.dpat.values)
    assert (np.isfinite(dp[:,0,0])==d.timing.values).all()
    if src=='bcn':np.testing.assert_array_equal(a[d.timing],np.load(P/'paper_v4'/'tmp'/'patient_landmarks.npy'))
    np.save(T/f'{src}_dp.npy',dp)
    print(src,'all local PAT and keys verified',len(d),flush=True)
if __name__=='__main__':run(sys.argv[1])

