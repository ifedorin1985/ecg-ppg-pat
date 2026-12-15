"""Report calibration after the first signal onset. Keep tests strictly later."""
from scores import read,score,frames,count,O,pd,np,T
from uncertainty import summarize
def data_live():
    base=read()
    records=[]
    for s in ['bcn','mq','mover','vital']:
        with np.load(T/f'{s}_live.npz') as z:
            records.append(pd.DataFrame(dict(delay=z['delay'],center=z['center'],anchor=z['anchor'],n=z['valid'])))
    b=pd.concat(records,ignore_index=True)
    assert len(base)==len(b)
    z=base.copy()
    for col in ['delay','center','anchor','n']:z[col]=b[col]
    z['after']=z.start>=(z.anchor+60)
    assert (z.n.gt(0)==z.center.notna()).all()
    return z
def run():
    dat=data_live()
    agg=[];results=[];details=[]
    for scope,x in frames(dat).items():
        for per,t in [('all',x),('after_timer',x[x.after])]:
            z=score(t)
            for site,g in [*list(z.groupby('site',sort=False)),('total',z),('non_MOVER',z[~z.site.isin(['EPIC','SIS'])])]:
                if g.empty or (site=='non_MOVER' and scope=='training'):continue
                a=g.drop_duplicates('unit').anchor
                m=g[~g.decide&g.cc_zero]
                row=count(g)
                row.pop('no_complete')
                agg.append(dict(scope=scope,period=per,site=site,
                        no_anchor=g.anchor.isna().sum(),waited=(g.anchor>0).sum(),waited_units=(a>0).sum(),
                        median_wait_if_late_s=a[a>0].median(),max_wait_s=a.max(),
                        **row,both_missing=len(m),both_up=m.up.sum(),both_cnn=m.CNN.sum(),both_res=m.ResNet.sum(),
                        pat_cc=100*g.hybrid_CC.mean()))
            if scope=='training' or per=='all':continue
            for site,q in [('total',z),('non_MOVER',z[~z.site.isin(['EPIC','SIS'])])]:
                for subset,u in [('all',q),('measured',q[q.measure]),('decisive',q[q.decide]),('silent',q[~q.decide]),
                                 ('unmeasured',q[~q.measure]),('tied',q[q.tie]),('both_silent',q[~q.decide&q.cc_zero])]:
                    if subset=='both_silent' and scope=='hard':continue
                    if len(u)==0:continue
                    results.extend(summarize(u,subset,scope=scope,period=per,site=site))
    t=pd.DataFrame(agg)
    t.to_csv(O/'live_coverage.csv',index=False,float_format='%.6f')
    u=pd.DataFrame(results)
    u.to_csv(O/'live_intervals.csv',index=False,float_format='%.6f')
    print(t[(t.scope=='hard')&(t.period=='after_timer') | (t.site=='total')].round(2).to_string(index=False))
    print(u[(u.site=='total')&(u.weighting!='sites')&((u.subset.isin(['silent','both_silent']) & (u.metric=='ResNet'))|((u.subset=='all')&(u.metric.isin(['hybrid_ResNet-hybrid_CC','hybrid_ResNet-coin'])))|((u.subset=='decisive') & (u.metric=='ResNet-PAT')))].round(2).to_string(index=False))
if __name__=='__main__':run()

