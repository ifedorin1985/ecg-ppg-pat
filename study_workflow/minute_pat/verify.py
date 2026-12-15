"""Count directly from raw landmark decisions with logical comparisons."""
from minute import np,pd,T,D,OLD,r
from pathlib import Path
from collections import Counter
O=D/'results'
summary=[]
for mode,csv in [('minute','coverage'),('retry','retry_coverage'),('live','live_coverage')]:
    df=pd.read_csv(O/(csv+'.csv'))
    if mode=='minute':df=df[df.minimum==1]
    accum=[]
    for s in ['bcn','mq','mover','vital']:
        d=r.keys(s)
        l=np.load(OLD/f'{s}_pred.npy')[:,0]
        p0=np.load(OLD/f'{s}_dp.npy')[:,0]
        with np.load(T/f'{s}_minute.npz') as z:
            a=z['bounds'][:,0]
            v=z['values']
            delta=v[:,1,-1]-v[:,0,-1]
            centers=z['center']
        start=np.zeros(len(d))
        if mode!='minute':
            with np.load(T/f'{s}_{mode}.npz') as alt:
                delta=alt['delay']
                centers=alt['center']
                if mode=='live':start=alt['anchor']
        for j,row in enumerate(d.itertuples()):
            measured=np.isfinite(delta[j])
            assert not measured or np.isfinite(centers[j])
            decided=measured and delta[j]!=0
            hard=(np.isnan(p0[j,1]) and l[j,0]==0)
            correct=(decided and (delta[j]<0)==bool(row.up))
            cnn=(l[j,1]>0)==bool(row.up)
            res=(l[j,2]>0)==bool(row.up)
            accum.append(dict(site=row.dataset,hard=bool(hard),after=a[j]>=start[j]+60,fit=np.isfinite(centers[j]),measured=measured,decisive=decided,correct=correct,
                cnn=cnn,res=res,hybrid=correct if decided else res,unanswered=not decided,miss_correct=res and not decided))
    full=pd.DataFrame(accum)
    for row in df.itertuples():
        f=full[full.hard] if row.scope=='hard' else full[(full.site=='VitalDB')==(row.scope=='training')]
        if row.site=='non_MOVER':f=f[~f.site.isin(['EPIC','SIS'])]
        elif row.site!='total':f=f[f.site==row.site]
        if row.period!='all':f=f[f.after]
        assert len(f)==row.pairs
        assert f.fit.sum()==row.fitted and f.measured.sum()==row.measured and f.decisive.sum()==row.decisive
        assert f.correct.sum()==row.correct and f.miss_correct.sum()==row.remaining_res
        assert np.isclose(100*f.hybrid.mean(),row.hybrid_res,atol=.00001)
        g=f[f.decisive]
        if len(g):
            assert np.isclose(100*g.correct.mean(),row.pat_dec,atol=.00001)
            assert np.isclose(100*g.cnn.mean(),row.cnn_dec,atol=.00001)
            assert np.isclose(100*g.res.mean(),row.res_dec,atol=.00001)
        if row.site=='total':
            summary.append(dict(rule=mode,scope=row.scope,period=row.period,pairs=len(f),measured=row.measured,
               decisive=len(g),pat_correct=int(g.correct.sum()),cnn_correct=int(g.cnn.sum()),res_correct=int(g.res.sum()),
               silent=row.missing_dir,cnn_if_silent=int(f[~f.decisive].cnn.sum()),res_if_silent=int(f.miss_correct.sum()),hybrid_res_correct=int(f.hybrid.sum())))
    print('Logical check',mode,len(df),'aggregate records OK')
z=pd.DataFrame(summary)
z.to_csv(O/'verified.csv',index=False)
print(z.round(2).to_string(index=False))
