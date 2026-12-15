"""Screen all complete recordings. Count similar pairs before consulting reference labels."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from art_triplets import window,OUT,ROOT
from seq_acquire import BASE

CACHE=ROOT/'collisions'
def read(source,case,sid):
    if source=='VitalDB':
        if (BASE/f'{case}_p.npy').exists():
            return [np.load(BASE/f'{case}_{k}.npy',mmap_mode='r') for k in 'epa']
        with np.load(ROOT/'vital_arrays'/f'{case}_{sid}.npz') as f:
            return f['e'],f['p'],np.load(ROOT/'art_arrays'/f'{case}.npy')
    if source=='Queensland':
        from uq_transfer import read as load
        return load(case)
    from mimic_dense_centers import load_signals
    return load_signals(case)

def process(job):
    from contrastive_ppg import waves
    source,case,sid=job
    dest=CACHE/f'{source}_{case}.npz'
    if dest.exists():return
    e,p,a=read(source,case,sid)
    times=[];hrs=[];press=[];amps=[];cycles=[];quality=[]
    for t in range(0,min(len(e),len(p),len(a))//500-9,10):
        w=window(e,p,a,t)
        if w is None:continue
        beats=waves(p[t*500:(t+10)*500])
        if len(beats)<6:continue
        half=len(beats)//2
        parts=np.stack([np.median(b,axis=0) for b in (beats,beats[:half],beats[half:])])
        z=parts-parts.mean(axis=1,keepdims=True)
        norm=np.linalg.norm(z,axis=1,keepdims=True)
        if norm.min()<1e-7:continue
        z/=norm
        q=z[1]@z[2]
        if q<.98:continue
        times.append(t);hrs.append(w['hr']);press.append(w['pp']);amps.append(w['amp']);cycles.append(z);quality.append(q)
    np.savez(dest,t=times,hr=hrs,pp=press,amp=amps,z=cycles,q=quality)

def jobs():
    vital=pd.concat([pd.read_csv(OUT/x) for x in ['art_triplet_counts.csv','seq_screening.csv']])
    assert vital.subject.nunique()==len(vital)==490
    m=pd.read_csv(OUT/'mimic_2h_common_counts.csv')
    return [('VitalDB',c,s) for c,s in vital[['case','subject']].itertuples(index=False,name=None)]+[('MIMIC',c,s) for c,s in m[['case','subject']].itertuples(index=False,name=None)]+[('Queensland',c,c) for c in [5,20,26,27]]

if __name__=='__main__':
    CACHE.mkdir(exist_ok=True)
    with ProcessPoolExecutor(5) as pool:
        for i,_ in enumerate(pool.map(process,jobs()),1):
            if i%100==0:print(i,flush=True)
