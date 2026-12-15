"""Single sensitivity analysis and the additional downstream controls."""
from scores import read,score,frames,count,O,pd,np,T
from uncertainty import summarize
def add_retry(a):
    records=[]
    for s in ['bcn','mq','mover','vital']:
        with np.load(T/f'{s}_retry.npz') as z:records.append(pd.DataFrame(dict(delay=z['delay'],center=z['center'])))
    b=pd.concat(records,ignore_index=True)
    assert len(a)==len(b)
    ok=a.n>0
    for col in ('delay','center'):np.testing.assert_array_equal(a.loc[ok,col],b.loc[ok,col])
    new=a.copy()
    new['n']=np.where(ok,a.n,b.center.notna().astype(int))
    new[['delay','center']]=b[['delay','center']]
    return new
def run():
    base=read()
    retry=add_retry(base)
    agg=[]; results=[]; other=[]
    for scope,x in frames(retry).items():
        for per,t in [('all',x),('after60',x[x.after])]:
            z=score(t)
            for site,g in [*list(z.groupby('site',sort=False)),('total',z),('non_MOVER',z[~z.site.isin(['EPIC','SIS'])])]:
                if g.empty or (site=='non_MOVER' and scope=='training'):continue
                agg.append(dict(scope=scope,period=per,site=site,**count(g)))
            if scope=='training':continue
            for site,q in [('total',z),('non_MOVER',z[~z.site.isin(['EPIC','SIS'])])]:
                if per=='all' and site!='total':continue
                for subset,u in [('all',q),('measured',q[q.measure]),('decisive',q[q.decide]),('silent',q[~q.decide]),
                                 ('unmeasured',q[~q.measure]),('tied',q[q.tie]),('both_silent',q[~q.decide&q.cc_zero])]:
                    if subset=='both_silent' and scope=='hard':continue
                    if len(u)==0:continue
                    results.extend(summarize(u,subset,scope=scope,period=per,site=site))
    for method,data in [('minute',base),('retry',retry)]:
        for scope,x in frames(data).items():
            q=score(x[x.after])
            for site,g in [*list(q.groupby('site',sort=False)),('total',q)]:
                m=g[~g.decide&g.cc_zero]
                other.append(dict(method=method,scope=scope,site=site,n=len(g),both_missing=len(m),units=m.unit.nunique(),
                    up=m.up.sum(),cnn=m.CNN.sum(),res=m.ResNet.sum(),
                    cnn_pct=m.CNN.mean()*100,res_pct=m.ResNet.mean()*100,
                    pat_cc=g.hybrid_CC.mean()*100,pat_res=g.hybrid_ResNet.mean()*100,
                    pat_cc_res=g.hybrid_CC.where(g.decide|~g.cc_zero,g.ResNet).mean()*100))
    t=pd.DataFrame(agg)
    t.to_csv(O/'retry_coverage.csv',index=False,float_format='%.6f')
    u=pd.DataFrame(results)
    u.to_csv(O/'retry_intervals.csv',index=False,float_format='%.6f')
    v=pd.DataFrame(other)
    v.to_csv(O/'controls.csv',index=False,float_format='%.6f')
    print(t[(t.scope=='hard')&(t.period=='all') | (t.site=='total')].round(2).to_string(index=False))
    print(u[(u.period=='after60')&(u.site=='total')&((u.subset.isin(['silent','both_silent']) & (u.metric=='ResNet'))|((u.subset=='all')&(u.metric.isin(['hybrid_ResNet-hybrid_CC','hybrid_ResNet-coin'])))|((u.subset=='decisive') & (u.metric=='ResNet-PAT')))].round(2).to_string(index=False))
    print(v[v.scope=='external'].round(2).to_string(index=False))
if __name__=='__main__':run()

