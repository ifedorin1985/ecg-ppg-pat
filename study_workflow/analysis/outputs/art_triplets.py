"""Run with python outputs/art_triplets.py. Uses original 80-case cohort and cached ECG/PPG."""
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import sys
import numpy as np
import pandas as pd
from scipy.signal import butter,sosfiltfilt,find_peaks
from vital_acquire import ROOT,track

OUT=ROOT.parent/'outputs'
def cohort():
    tracks=pd.read_csv(ROOT/'vital_tracks.csv')
    c=pd.read_csv(ROOT/'vital_cohort.csv').merge(tracks[tracks.tname=='SNUADC/ART'])
    assert len(c)==c.subjectid.nunique()==40
    return list(c.itertuples())

def download(c):
    dest=ROOT/'art_arrays'/f'{c.caseid}.npy'
    if not dest.exists():
        for attempt in range(3):
            try:
                np.save(dest,track(c.tid))
                break
            except OSError:
                if attempt==2: raise

def window(e,p,a,t):
    sl=slice(t*500,(t+10)*500)
    e,p,a=(np.asarray(x[sl],dtype=float) for x in (e,p,a))
    if not all(np.isfinite(x).all() for x in (e,p,a)): return
    if a.min()<25 or a.max()>250 or np.max(abs(np.diff(a)))>15: return
    z=sosfiltfilt(butter(3,[5,25],fs=500,btype='bandpass',output='sos'),e)
    sign=1 if np.quantile(z,.99)>-np.quantile(z,.01) else -1
    r=find_peaks(sign*z,distance=150,prominence=max(.05,np.quantile(sign*z,.98)*.45))[0]
    if len(r)<9 or len(r)>24:return
    rr=np.diff(r)/500
    if min(rr)<.33 or max(rr)>1.55 or np.std(rr)/np.mean(rr)>.13:return
    # Check arterial pulse morphology and one-to-one relation to electrical beats.
    peaks=find_peaks(a,distance=int(.65*np.median(rr)*500),prominence=8)[0]
    vals=[]; delays=[]
    for l,h in zip(r[:-1],r[1:]):
        peak=peaks[(peaks>=l+30)&(peaks<=min(h-1,l+240))]
        if len(peak)!=1: return
        peak=int(peak[0])
        base=np.min(a[l:peak])
        pp=a[peak]-base
        if not (35<=base<=150 and 60<=a[peak]<=240 and 10<=pp<=120):return
        vals.append(pp);delays.append((peak-l)/500)
    if np.std(delays)>.06:return
    vals=np.array(vals)
    if np.quantile(vals,.9)-np.quantile(vals,.1)>12:return
    half=len(vals)//2
    pp=np.array([np.median(g) for g in (vals,vals[::2],vals[1::2],vals[:half],vals[half:])])
    optical=sosfiltfilt(butter(3,[.5,8],fs=500,btype='bandpass',output='sos'),p)
    amp=np.quantile(optical,.95)-np.quantile(optical,.05)
    if amp<.1:return
    return dict(t=t,hr=60/np.median(rr),pp=pp,amp=amp)

def analyse(c):
    f=np.load(ROOT/'vital_arrays'/f'{c.caseid}_{c.subjectid}.npz')
    e,p=f['e'],f['p'];a=np.load(ROOT/'art_arrays'/f'{c.caseid}.npy')
    return analyse_arrays(c,e,p,a)

def analyse_arrays(c,e,p,a):
    w=[v for t in range(0,len(e)//500-9,10) if (v:=window(e,p,a,t)) is not None]
    rng=np.random.default_rng(2189+c.caseid)
    candidates=[]
    if not w:return dict(case=c.caseid,subject=c.subjectid,windows=0,overlapping=0,disjoint=0),[]
    times=np.array([x['t'] for x in w])
    hrs=np.array([x['hr'] for x in w])
    pressures=np.stack([x['pp'] for x in w])
    for i,A in enumerate(w):
        possible=np.flatnonzero((times-A['t']>=60)&(abs(hrs-A['hr'])<=5))
        delta=abs(pressures-A['pp'])
        for j in possible:
            k=possible[(times[possible]-times[j]>=60)&(abs(hrs[possible]-hrs[j])<=5)]
            gap=delta[j]-delta[k]
            valid=(np.maximum(delta[j,0],delta[k,0])>=10)&(abs(gap[:,0])>=8)
            valid&=np.all(np.sign(gap[:,:1])*gap[:,1:]>=5,axis=1)
            selected=k[valid]
            candidates.extend((u,i,j,h) for u,h in zip(rng.random(len(selected)),selected))
    used=set();rows=[]
    for _,i,j,k in sorted(candidates):
        if used.intersection([i,j,k]):continue
        used.update([i,j,k])
        if rng.random()<.5:j,k=k,j
        A,B,C=[w[h] for h in (i,j,k)]
        db,dc=[abs(X['pp'][0]-A['pp'][0]) for X in (B,C)]
        left,right=[abs(np.log(X['amp']/A['amp'])) for X in (B,C)]
        rows.append(dict(case=c.caseid,subject=c.subjectid,A=A['t'],B=B['t'],C=C['t'],
                         hr_A=A['hr'],hr_B=B['hr'],hr_C=C['hr'],pp_A=A['pp'][0],pp_B=B['pp'][0],pp_C=C['pp'][0],
                         correct='B' if db>dc else 'C',amp_win=float((left-right)*(db-dc)>0)+.5*(left==right)))
    return dict(case=c.caseid,subject=c.subjectid,windows=len(w),overlapping=len(candidates),disjoint=len(rows)),rows

if __name__=='__main__':
    cs=cohort()
    (ROOT/'art_arrays').mkdir(exist_ok=True)
    with ThreadPoolExecutor(5) as pool:list(pool.map(download,cs))
    if 'fetch' in sys.argv:sys.exit()
    result=[analyse(c) for c in cs]
    audit=pd.DataFrame([s for s,_ in result]); data=pd.DataFrame([x for _,rows in result for x in rows])
    audit.to_csv(OUT/'art_triplet_counts.csv',index=False)
    data.to_csv(OUT/'art_triplets.csv',index=False)
    print(audit.sum(),data.groupby('subject').amp_win.mean().mean(),data.amp_win.mean(),data.amp_win.sum(),data.subject.nunique(),flush=True)
