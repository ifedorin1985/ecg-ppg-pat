"""Paired, within-cohort cluster bootstrap. Outputs use percentage units."""
from scores import read,score,frames,O,pd,np
rng=np.random.default_rng(193)
N=20000
def bootstrap(d,cols):
    # frequency weights resample all observed clusters in each conditional analysis
    k=len(cols)
    numer=np.zeros((N,k)); denom=np.zeros(N)
    un=np.zeros((N,k)); co=np.zeros((N,k))
    units=d.groupby(['site','unit'])[cols].mean()
    for site,x in d.groupby('site'):
        g=x.groupby('unit')[cols]
        y=g.sum().to_numpy(dtype=float); n=g.size().to_numpy(dtype=float)
        ix=rng.multinomial(len(n),np.repeat(1/len(n),len(n)),size=N).astype(float)
        numer+=ix@y
        denom+=ix@n
        su=ix@(y/n[:,None])
        un+=su
        co+=su/len(n)
    return [('pairs',d[cols].mean().to_numpy(),numer/denom[:,None]),
        ('units',units.mean().to_numpy(),un/len(units)),
        ('sites',units.groupby(level=0).mean().mean().to_numpy(),co/d.site.nunique())]
def summarize(d,subset,**info):
    cols=['CNN','ResNet','CC','up','local_coin']
    gaps=[]
    if subset=='all':
        cols+=['coin','hybrid_CNN','hybrid_ResNet','hybrid_CC']
        for m in ['CNN','ResNet']:
            gaps.extend([(m,'coin'),('hybrid_'+m,'coin'),('hybrid_'+m,'hybrid_CC'),('hybrid_'+m,m)])
    elif subset in ('measured','decisive'):
        cols+=['PAT']
        gaps.extend([('CNN','PAT'),('ResNet','PAT'),('CC','PAT')])
    else:
        gaps.extend([('CNN','CC'),('ResNet','CC')])
    assert d[cols].notna().all().all()
    rec=[]
    for wt,point,draws in bootstrap(d,cols):
        base=dict(**info,subset=subset,n=len(d),units=d.unit.nunique(),sites=d.site.nunique(),weighting=wt)
        def emit(model,p,z):
            lo,hi=np.quantile(z,[.025,.975])
            rec.append(dict(**base,metric=model,estimate=100*p,low=100*lo,high=100*hi))
        for j,col in enumerate(cols):
            emit(col,point[j],draws[:,j])
        for ma,mb in gaps:
            a,b=cols.index(ma),cols.index(mb)
            emit(ma+'-'+mb,point[a]-point[b],draws[:,a]-draws[:,b])
    return rec
def run():
    data=read()
    result=[]
    for scope,sub in frames(data).items():
        if scope=='training':continue
        for period,z in [('all',sub),('after60',sub[sub.after])]:
            for name,part in [('total',z),('non_MOVER',z[~z.site.isin(['EPIC','SIS'])])]:
                if name!='total' and period!='after60':continue
                q=score(part)
                for subset,u in [('all',q),('measured',q[q.measure]),('decisive',q[q.decide]),
                                 ('silent',q[~q.decide]),('unmeasured',q[~q.measure]),('tied',q[q.tie]),
                                 ('no_fit',q[~q.fitted]),('both_silent',q[~q.decide&q.cc_zero])]:
                    if subset=='both_silent' and scope=='hard':continue
                    result.extend(summarize(u,subset,scope=scope,period=period,site=name))
    tab=pd.DataFrame(result)
    tab.to_csv(O/'intervals.csv',index=False,float_format='%.6f')
    f=tab[(tab.weighting=='pairs')&(tab.site=='total')]
    for name,q in f.groupby(['scope','period']):
        if name==('external','all'):continue
        print(name)
        u=q[((q.subset=='all') & q.metric.isin(['coin','hybrid_ResNet','hybrid_CC','hybrid_ResNet-coin','hybrid_ResNet-hybrid_CC','ResNet-coin','hybrid_ResNet-ResNet','local_coin'])) |
            (q.subset.isin(['measured','decisive'])&q.metric.isin(['PAT','CNN-PAT','ResNet-PAT'])) |
            (q.subset.isin(['silent','unmeasured','tied','both_silent'])&q.metric.isin(['CNN','ResNet','CC','ResNet-CC','local_coin']))]
        print(u[['subset','n','units','metric','estimate','low','high']].round(2).to_string(index=False))
if __name__=='__main__':run()

