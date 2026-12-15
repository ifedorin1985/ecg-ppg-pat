"""One-second anchor grid sensitivity, same 2h waveforms and eligibility as main test."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import wfdb
from art_triplets import window,OUT
from mimic_original_fetch import DEST,physical_channels

def load_signals(case):
    rid=f'{case:03d}'
    main=wfdb.rdheader(str(DEST/rid/rid))
    nframes=min(int(7200*main.fs),main.sig_len)
    data=np.full((3,round(nframes*500/main.fs)),np.nan,np.float32)
    pos=0
    for name,length in zip(main.seg_name,main.seg_len):
        n=min(length,nframes-pos)
        if n<=0:break
        if name!='~':
            base=DEST/rid/name
            h=wfdb.rdheader(str(base))
            names=[x.upper() for x in h.sig_name]
            idx=[next((names.index(k) for k in choices if k in names),None) for choices in
                 [('II','I','V','III','MCL1','AVF','ECG'),('PLETH','PLE','PLET'),('ABP','ART')]]
            if None not in idx:
                lo,hi=[round(q*500/main.fs) for q in (pos,pos+n)]
                for j,(signal,spf) in enumerate(physical_channels(base,h,idx)):
                    grid=np.arange(hi-lo)*h.fs*spf/500
                    data[j,lo:hi]=np.interp(grid,np.arange(len(signal)),signal)
        pos+=n
    return data

def patient(row):
    case,sid=row
    data=load_signals(case)
    # Cache QC; only compute the ranker's features after all three labels qualify.
    good={}
    for t in range(data.shape[1]//500-9):
        w=window(*data,t)
        if w:good[t]=w
    matches={}
    for t,w in good.items():
        labels=[]
        for lag in (180,300,420):
            if t-lag not in good or t+lag not in good:break
            b,c=good[t-lag],good[t+lag]
            if np.ptp([b['hr'],w['hr'],c['hr']])>5:break
            db,dc=abs(b['pp']-w['pp']),abs(c['pp']-w['pp'])
            gap=db-dc
            if max(db[0],dc[0])<10 or abs(gap[0])<8 or min(np.sign(gap[0])*gap[1:])<5:break
            labels.append(gap[0])
        if len(labels)==3:matches[t]=labels
    # Retain original disjoint centers first, then use a fixed seeded random order.
    baseline=pd.read_csv(OUT/'mimic_2h_common_scores.csv')
    locked=list(baseline.loc[baseline.case==case,'A'].unique().astype(int))
    assert set(locked)<=matches.keys()
    rng=np.random.default_rng(2189+case)
    rest=sorted(set(matches)-set(locked))
    taken=np.zeros(data.shape[1]//500,bool)
    rows=[]
    if matches:
        from transition_rank import optical_features
        with np.load(OUT/'vital_transition_lock.npz') as z:
            coef,scale=z['shape_coef'],z['shape_scale']
        for t in locked+list(rng.permutation(rest)):
            starts=[t+d for d in (0,-180,180,-300,300,-420,420)]
            if any(taken[s:s+10].any() for s in starts):continue
            for s in starts:taken[s:s+10]=True
            feat={s:optical_features(data[1,s*500:(s+10)*500]) for s in starts}
            for lag,gap in zip((180,300,420),matches[t]):
                v=abs(feat[t-lag]-feat[t])-abs(feat[t+lag]-feat[t])
                score=np.clip(v/scale,-6,6)@coef/np.sqrt(len(v))
                def win(s):return .5 if s==0 else int((s>0)==(gap>0))
                rows.append((sid,case,t,lag//60,gap<0,win(score),win(v[0])))
    return (sid,case,len(good),len(matches),len(rows)//3),rows

if __name__=='__main__':
    cohort=pd.read_csv(OUT/'mimic_2h_common_counts.csv')[['case','subject']].to_numpy()
    counts=[];rows=[]
    with ProcessPoolExecutor(max_workers=5) as pool:
        for a,r in pool.map(patient,cohort):
            counts.append(a);rows.extend(r)
    pd.DataFrame(counts,columns=['subject','case','windows','common','kept']).to_csv(OUT/'mimic_2h_dense_counts.csv',index=False)
    d=pd.DataFrame(rows,columns=['subject','case','A','lag','late','shape','amp'])
    d.to_csv(OUT/'mimic_2h_dense_scores.csv',index=False)
    print(d.subject.nunique(),len(d)//3)
