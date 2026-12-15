"""Aggregate only. Reuse the exact, ordered frozen predictions."""
from minute import D,T,OLD,r,np,pd
O=D/'results'
O.mkdir(exist_ok=True)
sites=['Barcelona','MIMIC','Queensland','EPIC','SIS']
def read():
    allrows=[]
    for s in ['bcn','mq','mover','vital']:
        d=r.keys(s)
        with np.load(T/f'{s}_minute.npz') as a:
            v=a['values']
            dp=v[:,1]-v[:,0]
            times=a['bounds']
            n=a['valid'].astype(int)
            blocks=a['complete'].astype(int)
            center=a['center']
        np.testing.assert_array_equal(dp[:,:2],np.load(OLD/f'{s}_dp.npy')[:,0,:])
        pred=np.load(OLD/f'{s}_pred.npy')[:,0,:]
        assert np.isfinite(pred).all() and (pred[:,1:]!=0).all()
        assert (n<=blocks).all() and (blocks<=6).all()
        assert np.isnan(dp[n==0,2]).all()
        mask=~np.isfinite(dp[:,1])&(pred[:,0]==0)
        y=d.up.astype(int).values*2-1
        frame=pd.DataFrame(dict(site=d.dataset,unit=d.dataset+'_'+d.subject.astype(str),hard=mask,
                       after=(times>=60).all(1),start=times[:,0],blocks=blocks,n=n,center=center,
                       local=dp[:,0],delay=dp[:,2],up=(y==1).astype(int),
                       CNN=.5+.5*np.sign(pred[:,1])*y,ResNet=.5+.5*np.sign(pred[:,2])*y,
                       CC=.5+.5*np.sign(pred[:,0])*y,cc_zero=(pred[:,0]==0)))
        if 'case' in d:
            assert d.groupby(['dataset','subject']).case.nunique().max()==1
        allrows.append(frame)
    a=pd.concat(allrows,ignore_index=True)
    b=a[a.hard]
    assert list(b.groupby('site').size().reindex(sites))==[268,149,11,38,25]
    assert len(b)==491 and b.unit.nunique()==68 and b.up.sum()==255
    assert b.CNN.sum()==297 and b.ResNet.sum()==296
    assert b.local.notna().sum()==489 and ((b.local.fillna(0)!=0)).sum()==444
    assert len(a[a.site!='VitalDB'])==3065 and len(a[a.site=='VitalDB'])==959
    return a

def score(d,threshold=1):
    g=d.copy()
    g['fitted']=g.n>=threshold
    g['measure']=g.fitted&g.delay.notna()
    g['tie']=g.measure&(g.delay==0)
    g['decide']=g.measure&~g.tie
    g['PAT']=(.5-.5*np.sign(g.delay)*(2*g.up-1)).where(g.measure)
    g['coin']=g.PAT.fillna(.5)
    for m in ('CNN','ResNet'):
        g['hybrid_'+m]=g.PAT.where(g.decide,g[m])
    g['hybrid_CC']=g.PAT.where(g.decide,g.CC)
    g['local_coin']=(.5-.5*np.sign(g.local)*(2*g.up-1)).fillna(.5)
    return g

def count(q):
    m=q[q.measure]
    a=q[q.decide]
    h=q[~q.decide]
    return dict(pairs=len(q),units=q.unit.nunique(),up=q.up.sum(),overlap=(~q.after).sum(),
            fitted_units=q[q.fitted].unit.nunique(),fitted=q.fitted.sum(),no_complete=(q.blocks==0).sum(),
            no_fit=(~q.fitted).sum(),failed=(q.fitted&~q.measure).sum(),measured=len(m),tied=q.tie.sum(),
            decisive=len(a),correct=a.PAT.sum(),incorrect=len(a)-a.PAT.sum(),
            pat_meas=100*m.PAT.mean(),cnn_meas=100*m.CNN.mean(),res_meas=100*m.ResNet.mean(),
            pat_dec=100*a.PAT.mean(),cnn_dec=100*a.CNN.mean(),res_dec=100*a.ResNet.mean(),
            missing_dir=len(h),remaining_units=h.unit.nunique(),remaining_up=h.up.sum(),
            remaining_cnn=h.CNN.sum(),remaining_res=h.ResNet.sum(),remaining_cnn_pct=100*h.CNN.mean(),remaining_res_pct=100*h.ResNet.mean(),
            pat_coin=100*q.coin.mean(),cnn_all=100*q.CNN.mean(),res_all=100*q.ResNet.mean(),
            hybrid_cnn=100*q.hybrid_CNN.mean(),hybrid_res=100*q.hybrid_ResNet.mean(),
            local_measured=q.local.notna().sum(),local_decisive=(q.local.fillna(0)!=0).sum())

def frames(data):
    return dict(hard=data[data.hard],external=data[data.site!='VitalDB'],training=data[data.site=='VitalDB'])
def tables(data):
    total=[]
    for scope,sub in frames(data).items():
        for when,t in [('all',sub),('after60',sub[sub.after])]:
            for minimum in (1,3):
                full=score(t,minimum)
                for site,q in [*list(full.groupby('site',sort=False)),('total',full),('non_MOVER',full[~full.site.isin(['EPIC','SIS'])])]:
                    if q.empty or (site=='non_MOVER' and scope=='training'):continue
                    total.append(dict(scope=scope,period=when,minimum=minimum,site=site,**count(q)))
    tab=pd.DataFrame(total)
    assert (tab.no_fit+tab.failed+tab.tied+tab.decisive==tab.pairs).all()
    tab.to_csv(O/'coverage.csv',index=False,float_format='%.5f')
    z=tab[(tab.minimum==1)&(tab.period=='all')]
    print(z[['scope','site','pairs','units','overlap','fitted_units','fitted','no_complete','no_fit','failed','measured','tied','decisive','correct','incorrect','pat_meas','cnn_meas','res_meas']].round(2).to_string(index=False))
    print(tab[(tab.scope=='hard')&(tab.site=='total')].round(2).to_string(index=False))
    return tab
if __name__=='__main__':tables(read())

