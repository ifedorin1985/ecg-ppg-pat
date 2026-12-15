"""First 60 s calibration, one frozen centre per original record."""
from pathlib import Path
import os, sys, json, re
from zipfile import ZipFile
from collections import defaultdict
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parent
T=D/'tmp'
T.mkdir(exist_ok=True)
sys.path.insert(0,str(D.parent/'joint_audit'))
import recover as r
OLD=r.T
r.T=T
root=Path(os.environ.get('ORIGINAL_SIGNAL_DIR','original_signals'))
optical=r.funcs(r.A/'direction_features.py',['mad','optical'],dict(np=np,P=r.L,sosfiltfilt=r.sosfiltfilt,find_peaks=r.find_peaks))['optical']
fx=r.funcs(r.B/'screen.py',['assemble','unsup'],dict(np=np,E=r.E,sosfiltfilt=r.sosfiltfilt,find_peaks=r.find_peaks))
def estimate(x):
    assert x.shape==(2,30000)
    complete=0
    delays=[]
    for e,p in x.reshape(2,6,5000).transpose(1,0,2):
        if not (np.isfinite(e).all() and np.isfinite(p).all()):continue
        complete+=1
        o=optical(p)
        if o is None:continue
        lag=fx['unsup'](e,o[1])
        if lag is not None:delays.append(lag)
    lag=10*np.rint(np.median(delays)/10) if delays else np.nan
    return complete,len(delays),lag

def blank(): return np.full((2,30000),np.nan,float)
def bcn_minute(path):
    import vitaldb
    keys=['ECG_WAV','PLETH']
    vf=vitaldb.VitalFile(str(path),track_names=keys)
    out=blank()
    for j,k in enumerate(keys):
        track=vf.trks[k]
        z=fx['assemble'](track,30000)[0]
        step=int(500/track.srate)
        # Hold the last sample only within its own native sample period.
        tail=np.flatnonzero(np.isfinite(z[-step:]))
        if len(tail):
            last=len(z)-step+tail[-1]
            z[last+1:]=z[last]
        out[j]=z
    return out

def vital_minute(case,sid):
    out=blank()
    if (root/'seq_vital'/f'{case}_p.npy').exists():
        a=[np.load(root/'seq_vital'/f'{case}_{k}.npy',mmap_mode='r')[:30000] for k in 'ep']
    else:
        with np.load(root/'vital_arrays'/f'{case}_{int(sid)}.npz') as f:
            a=[f[k][:30000] for k in 'ep']
    for j,signal in enumerate(a):out[j,:len(signal)]=signal
    return out

def mimic_minute(case):
    import wfdb
    physical=r.funcs(r.A/'mimic_original_fetch.py',['physical_channels'],dict(np=np,wfdb=wfdb))['physical_channels']
    rid=f'{case:03d}'
    folder=root/'mimic_original'/rid
    main=wfdb.rdheader(str(folder/rid))
    nframes=min(int(60*main.fs),main.sig_len)
    data=blank()
    pos=0
    for name,length in zip(main.seg_name,main.seg_len):
        if pos>=nframes:break
        n=min(length,nframes-pos)
        if n<=0:continue
        if name!='~':
            base=folder/name
            h=wfdb.rdheader(str(base))
            names=[x.upper() for x in h.sig_name]
            idx=[next((names.index(k) for k in choices if k in names),None) for choices in
                 [('II','I','V','III','MCL1','AVF','ECG'),('PLETH','PLE','PLET')]]
            if None not in idx:
                assert main.fs==h.fs
                lo,hi=[round(q*500/main.fs) for q in (pos,pos+n)]
                for j,(signal,spf) in enumerate(physical(base,h,idx)):
                    signal=signal[:n*spf]
                    grid=np.arange(hi-lo)*h.fs*spf/500
                    data[j,lo:hi]=np.interp(grid,np.arange(len(signal)),signal).astype('f')
        pos+=n
    return data

def uq_minute(case):
    raw=np.full((6000,2),np.nan,dtype=np.float32)
    with ZipFile(root/'queensland'/f'case{case:02}_first2h.zip') as z:
        files=sorted(n for n in z.namelist() if re.search(r'fulldata_\d+\.csv$',n,re.I))
        assert files
        for name in files[:12]:
            with z.open(name) as f:
                cols=['RelativeTimeMilliseconds','ECG','Pleth']
                g=pd.read_csv(f,usecols=cols,encoding='latin1',index_col=False)[cols].apply(pd.to_numeric,errors='coerce')
            ts=g.iloc[:,0].to_numpy()
            assert np.isfinite(ts).all() and (ts%10==0).all()
            idx=ts.astype(int)//10
            valid=(idx>=0)&(idx<len(raw))
            raw[idx[valid]]=g.iloc[valid,1:].to_numpy()
            if idx.max()>=5999:break
    return np.stack([np.interp(np.arange(30000)/5,np.arange(6000),x).astype(np.float32) for x in raw.T])

def mover_index():
    units=defaultdict(list)
    for s in ['e1','e2','e3','sis']:
        for line in (r.M/(s+'.index')).read_text().splitlines():
            z=json.loads(line)
            if z.get('case'):units[('SIS' if s=='sis' else 'EPIC',z['case'])].append(z)
    return dict(enumerate(sorted(units.items()),1))

def mover_minute(rows):
    start=min(z['start'] for z in rows if 'raw' in z)
    out=blank()
    chunks=[z for z in rows if 'raw' in z and z['start']<start+60]
    assert len(chunks)==1
    with np.load(r.M/'decoded'/chunks[0]['raw']) as dy:
        dt=dy['dt']-start
        h=dy['h']
        batch=dy['y'][:,:4]
        first=np.r_[0,np.cumsum(h)[:-1]]
        assert dt[0]==0
        for j in range(0,min(60,len(h)-9),10):
            stamps=dt[j:j+10]
            if stamps.min()<0 or stamps.max()>=60 or stamps[0]>50:continue
            if not (h[j:j+10]==100).all() or np.max(np.abs(stamps-stamps[0]-np.arange(10)))>1.05 or np.max(abs(np.diff(stamps)-1))>1.05:continue
            y=batch[first[j]:first[j]+1000]
            if y.min()==-32768 or y.max()==32767:continue
            for i,v in enumerate((y[:,:3].reshape(-1),y[:,3])):
                out[i,j*500:(j+10)*500]=np.interp(np.arange(5000)*(len(v)/5000),np.arange(len(v)),v)
    return out

def calibrate(src,d):
    # Restrict the list to record keys, with no labels or pressure columns.
    cols=['dataset','subject']+(['case'] if src in ['mq','vital'] else [])
    keys=d[cols].drop_duplicates()
    if src=='bcn':files=pd.read_csv(r.B/'selection.csv').set_index('session_id')['filename']
    if src=='mover':units=mover_index()
    rows=[]
    for i,row in enumerate(keys.itertuples(),1):
        name=row.dataset
        if src=='bcn':sample=bcn_minute(r.B/'bcn'/files.at[row.subject])
        elif src=='mover':
            (ds,_),group=units[row.subject]
            assert ds==name
            sample=mover_minute(group)
        elif name=='VitalDB':sample=vital_minute(row.case,row.subject)
        elif name=='MIMIC':sample=mimic_minute(row.case)
        elif name=='Queensland':sample=uq_minute(row.case)
        else:raise ValueError(name)
        rows.append(estimate(sample))
        if i%30==0:print(src,'first minutes',i,flush=True)
    keys=keys.copy()
    keys[['complete','valid','center']]=np.array(rows)
    keys.to_csv(T/f'{src}_cal.csv',index=False)
    return d[cols].merge(keys,on=cols,validate='many_to_one',how='left')

def times(src,d):
    if src=='bcn':
        t=np.empty((len(d),2),int)
        for sid,q in d.groupby('subject',sort=False):
            with np.load(r.B/'cache'/f'{int(sid)}.npz') as f:t[q.index]=f['t']
        return t
    return d[['A_sec','B_sec'] if src=='mover' else ['start','end']].to_numpy()

def run(src):
    d=r.keys(src)
    cc=calibrate(src,d)
    assert len(cc)==len(d)
    assert (cc['valid'].gt(0)==cc.center.notna()).all()
    print(src,'calibration saved',flush=True)
    bounds=times(src,d)
    assert (bounds[:,0]>=0).all() and ((bounds[:,1]-bounds[:,0])>=60).all()
    e,p=r.recover(src,d)
    print(src,'raw test signals verified',len(d),flush=True)
    values=np.full((len(d),2,3),np.nan)
    for i,row in enumerate(cc.itertuples()):
        for w in range(2):
            z=r.sosfiltfilt(r.E,e[i,w].astype(float))
            v=r.pat['slopes'](p[i,w])
            dv=np.gradient(v)
            thr=.45*np.quantile(dv,.975)
            rh=r.pat['beats'](z)
            for j,c in enumerate([r.centers[row.dataset],710,row.center]):
                if np.isfinite(c):
                    values[i,w,j]=r.pat['locate'](rh,dv,thr,int(c)//2,v)
    dp=values[:,1]-values[:,0]
    np.testing.assert_array_equal(dp[:,:2],np.load(OLD/f'{src}_dp.npy')[:,0,:])
    np.testing.assert_array_equal(dp[:,0],d.dpat.to_numpy())
    np.savez(T/f'{src}_minute.npz',bounds=bounds,values=values,valid=cc.valid.to_numpy(),complete=cc.complete.to_numpy(),center=cc.center.to_numpy())
    print(src,'both baseline detectors reproduced. Done',flush=True)
if __name__=='__main__':run(sys.argv[1])

