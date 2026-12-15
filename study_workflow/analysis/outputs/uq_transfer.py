"""External UQ evaluation. Reads author-synchronized 100 Hz waveforms; never fills gaps."""
import re
from zipfile import ZipFile
import numpy as np
import pandas as pd
from uq_acquire import D
from symmetric_transfer import choose,score,report,window,OUT,CKPT

def common(w,case):
    rng=np.random.default_rng(2189+case); candidates=[]
    for t,a in sorted(w.items()):
        episode=[]
        for lag in (180,300,420):
            if t-lag not in w or t+lag not in w:break
            b,c=w[t-lag],w[t+lag]
            if np.ptp([item['hr'] for item in (a,b,c)])>5:break
            dl,dr=[abs(item['pp']-a['pp']) for item in (b,c)]
            gap=dl-dr
            if max(dl[0],dr[0])<10 or abs(gap[0])<8 or min(np.sign(gap[0])*gap[1:])<5:break
            episode.append(dict(case=case,subject=case,A=t,B=t-lag,C=t+lag,lag=lag//60,y=gap[0]>0,late=gap[0]<0))
        if len(episode)==3:candidates.append((rng.random(),t,episode))
    used=set();rows=[]
    for _,t,ep in sorted(candidates):
        parts={t,t-180,t+180,t-300,t+300,t-420,t+420}
        if parts.isdisjoint(used):
            used.update(parts);rows.extend(ep)
    return rows

def read(case):
    raw=np.full((720000,3),np.nan,dtype=np.float32)
    with ZipFile(D/f'case{case:02}_first2h.zip') as z:
        files=sorted(n for n in z.namelist() if re.search(r'fulldata_\d+\.csv$',n,re.I))
        assert files
        for name in files[:12]:
            with z.open(name) as f:
                cols=['RelativeTimeMilliseconds','ECG','Pleth','ART']
                g=pd.read_csv(f,usecols=cols,encoding='latin1',index_col=False)[cols].apply(pd.to_numeric,errors='coerce')
            ts=g.iloc[:,0].to_numpy()
            assert np.isfinite(ts).all() and (ts%10==0).all()
            idx=ts.astype(int)//10
            valid=(idx>=0)&(idx<len(raw))
            raw[idx[valid]]=g.iloc[valid,1:].to_numpy()
    pos=np.arange(len(raw)*5)/5
    return [np.interp(pos,np.arange(len(raw)),x).astype(np.float32) for x in raw.T]

if __name__=='__main__':
    arrays=D/'arrays';arrays.mkdir(exist_ok=True)
    survey=pd.read_csv(D/'survey.csv')
    assert len(survey)==survey.case.nunique()==32
    tables={k:[] for k in ['32min','5min','2h_common','2h_variable']}
    audit=[]
    for case in survey.loc[survey.arterial_trend,'case']:
        e,p,a=read(case)
        np.savez_compressed(arrays/f'{case}_{case}.npz',p=p)
        w={t:v for t in range(0,7200,10) if (v:=window(e,p,a,t)) is not None}
        pre={t:v for t,v in w.items() if t<1920}
        selections=[choose(pre,case,case,False),choose(pre,case,case,True),common(w,case),choose(w,case,case,False)]
        for dest,rows in zip(tables.values(),selections):dest.extend(rows)
        counts=np.isfinite(np.stack([e,p,a])[:,:960000]).all(0).sum()/500
        audit.append([case,counts,len(pre),len(w),*[len(s) for s in selections]])
    pd.DataFrame(audit,columns=['case','sync_seconds_32','windows32','windows2h',*tables]).to_csv(OUT/'uq_symmetric_counts.csv',index=False)
    print('audit',audit)
    with np.load(CKPT) as lock:
        for key,rows in tables.items():
            df=pd.DataFrame(rows)
            if len(df):
                assert ((df.B+df.C)==2*df.A).all()
                score(df,arrays,True,(None,[None,None]),lock)
                print(key,len(df),df.groupby('case')[['shape','amp','pap']].agg(['count','sum']).to_string())
                if df.late.nunique()==2:report(df)
            df.to_csv(OUT/f'uq_symmetric_{key}.csv',index=False)


