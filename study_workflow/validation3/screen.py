"""Barcelona screen. The frozen model output is never used in screening."""
from collect import P as HERE,sel,DATA,sha
from pathlib import Path
import sys, time, math, json, hashlib, numpy as np, warnings
from collections import Counter
sys.path.insert(0,str(HERE.parent/'analysis'/'outputs'))
from direction_features import P,E,F,sosfiltfilt,find_peaks,optical
from art_triplets import window
from collision_pairs import match
from direction_lag import estimate
from scipy.signal import resample_poly
import vitaldb
C=HERE/'cache';C.mkdir(exist_ok=True)
NAMES=['ECG_WAV','PLETH','BP_WAV']
def assemble(track,n):
    hz=track.srate
    assert track.fmt==1 and hz in (125,250,500)
    step=int(500/hz)
    # Read packet timestamps directly. Never concatenate disjoint records.
    recs=track.recs
    values=np.full(n,np.nan,dtype=np.float32)
    starts=np.asarray([round(r['dt']*500) for r in recs],dtype=int)
    sizes=np.asarray([len(r['val']) for r in recs],dtype=int)
    ix=np.flatnonzero((starts>=0)&(starts<n)&(sizes>0))
    order=ix[np.argsort(starts[ix],kind='stable')]
    repeated=conflicts=0
    bad=[]
    last=-1
    for j in order:
        k=starts[j]; v=recs[j]['val']; b=min(n,k+len(v)*step)
        if k==last:
            repeated+=1
            if not np.array_equal(v,prev,equal_nan=True):
                conflicts+=1;bad.append((k,min(n,k+max(len(v),len(prev))*step)))
            continue
        if last>=0 and k<last+len(prev)*step-1:bad.append((k,min(n,last+len(prev)*step)))
        values[k:b:step]=v[:(b-k+step-1)//step]
        last=k;prev=v
    if step>1:
        points=np.flatnonzero(np.isfinite(values))
        if len(points)>1:
            gaps=np.flatnonzero(np.diff(points)>step+1)
            a,b=points[0],points[-1]+1
            # Interpolate within adjacent native samples only.
            values[a:b]=np.interp(np.arange(a,b),points,values[points])
            for j in gaps:values[points[j]+1:points[j+1]]=np.nan
    for l,r in bad:values[l:r]=np.nan
    return values,repeated,conflicts
def corr64(v):
    peaks=find_peaks(v,distance=150,prominence=.22)[0]
    beats=np.asarray([np.interp(np.linspace(i,j,64),np.arange(i,j+1),v[i:j+1]) for i,j in zip(peaks,peaks[1:]) if 165<=j-i<=775])
    if len(beats)<6:return
    half=len(beats)//2
    parts=np.stack([np.median(b,axis=0) for b in (beats,beats[:half],beats[half:])])
    zz=parts-parts.mean(1,keepdims=True);norms=np.linalg.norm(zz,axis=1,keepdims=True)
    if norms.min()<1e-7:return
    zz/=norms
    if zz[1]@zz[2]>=.98:return zz[0]
def unsup(e,v):
    z=sosfiltfilt(E,e.astype(float))
    sign=1 if np.quantile(z,.99)>-np.quantile(z,.01) else -1
    r=find_peaks(sign*z,distance=150,prominence=max(.05,np.quantile(sign*z,.98)*.45))[0]
    if len(r)<9 or len(r)>24:return
    rr=np.diff(r)/500
    if min(rr)<.33 or max(rr)>1.55 or np.std(rr)/np.mean(rr)>.13:return
    v=np.gradient(v);lag=[]
    for i,j in zip(r,r[1:]):
        k=int(np.argmax(v[i:j]))
        if 2<k<j-i-3 and v[i+k]>.001:lag.append(2*k)
    if len(lag)>=6 and np.median(abs(lag-np.median(lag)))<=20:return np.median(lag)
def process(row):
    sid=int(row['session_id'])
    path=DATA/row['filename']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sha['vitals/'+path.name]
    info=dict(sid=sid,three=0,complete=0,screened=0,good=0,near=0,change=0,dup=0,conflict=0,center=None)
    vf=vitaldb.VitalFile(str(path),track_names=NAMES)
    if not all(k in vf.trks and vf.trks[k].recs for k in NAMES):return info
    info['three']=1
    assert vf.trks['BP_WAV'].unit.lower()=='mmhg'
    m=min(720,int(float(row['duration_seconds'])//10))
    n=m*5000
    signals=[]
    for k in NAMES:
        v,r,c=assemble(vf.trks[k],n)
        info['dup']+=r;info['conflict']+=c
        signals.append(v.reshape(m,5000))
    del vf
    e,p,a=signals
    usable=np.flatnonzero(np.isfinite(e).all(1)&np.isfinite(p).all(1)&np.isfinite(a).all(1))
    info['complete']=len(usable)
    # Episode breaks are measured on the unfiltered jointly available clock.
    episodes=np.zeros(m,int)
    if len(usable)>1:episodes[usable]=np.r_[0,np.cumsum(np.diff(usable)>13)]
    rows=[];lags=[]
    for k in usable:
        if np.min(a[k])<25 or np.max(a[k])>250:continue
        opt=optical(p[k])
        if opt is None:continue
        dt=unsup(e[k],opt[1])
        if dt is not None:lags.append(dt)
        w=window(e[k],p[k],a[k],0)
        if w is None:continue
        info['screened']+=1
        z=corr64(opt[1])
        if z is not None:rows.append((k,w['hr'],w['pp'],w['amp'],z))
    if lags:info['center']=float(np.median(lags))
    info['good']=len(rows)
    if len(rows)<2:return info
    t,h,pp,amp,z=[np.asarray(v) for v in zip(*rows)]
    i,j=np.triu_indices(len(rows),1)
    ok=(t[j]-t[i]>=6)&(abs(h[i]-h[j])<=5)&(episodes[t[i]]==episodes[t[j]])
    i,j=i[ok],j[ok]
    corr=(z@z.T)[i,j]
    ratio=np.maximum(amp[i],amp[j])/np.minimum(amp[i],amp[j])
    near=(corr>=.995)&(ratio<=1.10)
    order=np.random.default_rng(3721+sid).permutation(len(i))
    picks=list(match(i,j,order[near[order]]))
    info['near']=len(picks)
    assert len(set(i[picks])|set(j[picks]))==2*len(picks)
    delta=pp[j]-pp[i]
    strong=(abs(delta[:,0])>=10)&((np.sign(delta[:,:1])*delta[:,1:]).min(1)>=8)
    keep=np.array([q for q in picks if strong[q]],dtype=int)
    info['change']=len(keep)
    if len(keep):
        at=np.stack([t[i[keep]],t[j[keep]]],1)
        f=C/f'{sid}.npz'
        assert sum(q.stat().st_size for q in C.glob('*.npz'))+len(keep)*85000<1_300_000_000
        np.savez(f,t=at*10,e=e[at],p=p[at],delta=delta[keep],corr=corr[keep],ratio=ratio[keep],dhr=abs(h[i[keep]]-h[j[keep]]))
    return info
def work(num,total):
    t=time.monotonic();i=0;ready=0
    while True:
        files=[r for r in sel[num::total] if not (C/(r['session_id']+'.json')).exists()]
        if not files:break
        found=False
        for row in files:
            sid=row['session_id']
            if not (DATA/row['filename']).exists():continue
            found=True
            result=process(row)
            (C/f'{sid}.json').write_text(json.dumps(result))
            i+=1;ready+=result['change']
            if i in [1,5] or i%20==0:print(num,i,'changed pairs',ready,'sec',round(time.monotonic()-t,2),flush=True)
        if not found:
            if (HERE/'transfer_done.txt').exists():break
            time.sleep(3)
    print('done',num,i,ready,round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':work(int(sys.argv[1]),int(sys.argv[2]))
