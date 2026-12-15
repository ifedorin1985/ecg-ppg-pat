"""Frozen, post hoc joint mask audit. Outputs are aggregate results only."""
from recover import *
O=D/'results'
sites=['Barcelona','MIMIC','Queensland','EPIC','SIS','VitalDB']
models=['CNN','ResNet1D']
assert hashlib.sha256((D/'plan.md').read_bytes()).hexdigest().lower()=='b89f319686990a2a19a77403e91e3da07403df00cc873e5acb18687767fab0ef'
def read():
    info={}
    for block in ['bcn','mq','mover','vital']:
        pairs=keys(block)
        pred=np.load(T/f'{block}_pred.npy')
        pat=np.load(T/f'{block}_dp.npy')
        assert pred.shape==(len(pairs),10,3) and pat.shape==(len(pairs),10,2)
        np.testing.assert_array_equal(pat[:,0,0],pairs.dpat.to_numpy())
        for name,g in pairs.groupby('dataset'):
            ii=g.index.to_numpy()
            info[name]=(g.reset_index(drop=True),pred[ii],pat[ii])
    assert sum(len(info[h][0]) for h in sites[:-1])==3065
    assert sum(info[h][0].timing.sum() for h in sites[:-1])==2960
    return info
def nullcheck(v,g):
    u=v-.5
    k=u[abs(u)>1e-10]
    n=len(k)
    if len(v)<2:return np.nan
    if n==0:return 1.
    if n<=17:
        w=np.zeros(1)
        for q in k:w=np.r_[w+q,w-q]
        return np.mean(w>=k.sum()-1e-10)
    pos=0
    for _ in range(20):
        signs=2*g.integers(0,2,size=(5000,n),dtype=np.int8)-1
        pos+=np.sum((signs@k)>=k.sum()-1e-10)
    return (pos+1)/100001
def bounds(t,n):
    t=t[np.isfinite(t)]
    if n<=1 or not len(t):return np.nan,np.nan
    return np.quantile(t*100,[.025,.975])
def div(a,b):
    return np.divide(a,b,out=np.full(np.shape(a),np.nan,dtype=float),where=b!=0)
def calc(info):
    output=[];numrows=[];cells=[]
    for h in sites:
        d,s,p=info[h]
        for cohort,sub in [('all',np.ones(len(d),bool)),('matched',d.timing.values)]:
            unit=d.subject.to_numpy()[sub];y=d.up.to_numpy()[sub]
            for frame,j in [('local',0),('source',1)]:
                for condition,sel in [('original',[0]),('center',[1]),('grid',list(range(1,10))),('nonzero',list(range(2,10)))]:
                    pat=p[sub][:,sel,j]
                    pred=s[sub][:,sel,:]
                    tie=pred[:,:,0]==0
                    for gate in ['failed','failed_or_equal']:
                        fail=~np.isfinite(pat)
                        if gate=='failed_or_equal':fail|=pat==0
                        joint=fail&tie
                        qn=joint.sum(1)
                        ip,ic=np.where(joint)
                        a,ui=np.unique(unit[ip],return_inverse=True)
                        n=len(a)
                        meta=dict(dataset=h,cohort=cohort,frame=frame,condition=condition,gate=gate,available_pairs=len(unit),total=len(unit)*len(sel),pat_no=fail.sum(),corr_zero=tie.sum(),joint=len(ip),unique_pairs=(qn>0).sum(),every_offset=(qn==len(sel)).sum(),units=n)
                        if condition=='grid' and gate=='failed':
                            for k in range(len(sel)):
                                b=joint[:,k]
                                cells.append(dict(dataset=h,cohort=cohort,frame=frame,ms=G[k],joint=b.sum(),units=len(np.unique(unit[b]))))
                        numrows.append(meta)
                        if not len(ip):continue
                        g=np.random.default_rng(211)
                        cnt=np.bincount(ui)
                        def mean(z):return np.bincount(ui,weights=z,minlength=n)/cnt
                        hit=y[ip].astype(float)
                        pos=mean(hit)
                        dominant=max(pos.mean(),1-pos.mean())
                        # bootstrap whole units, using identical unit draws across methods
                        sample=g.integers(0,n,size=(20000,n))
                        Pboot=pos[sample].mean(1)
                        for z,m in enumerate(models):
                            sign=np.sign(pred[ip,ic,z+1])
                            correct=.5+.5*sign*(2*hit-1)
                            u=mean(correct)
                            pu=mean(hit*correct)
                            nu=u-pu
                            prob=u.mean()
                            ba=.5*(div(pu.mean(),pos.mean())+div(nu.mean(),1-pos.mean()))
                            pb=u[sample].mean(1)
                            blo,bhi=bounds(pb,n)
                            sb=pu[sample].mean(1)
                            baboot=.5*(div(sb,Pboot)+div(pb-sb,1-Pboot))
                            balo,bahi=bounds(baboot,n)
                            mlo,mhi=bounds(pb-np.maximum(Pboot,1-Pboot),n)
                            frequency=mean(correct/qn[ip])/mean(1/qn[ip])
                            # each pair contributes equal weight within a unit in this diagnostic
                            output.append(dict(**meta,model=m,accuracy=prob*100,lo=blo,hi=bhi,correct_equiv=correct.sum(),row_weighted=correct.mean()*100,
                                equal_pair_in_unit=frequency.mean()*100,
                                up=pos.mean()*100,majority=dominant*100,above_majority=(prob-dominant)*100,maj_lo=mlo,maj_hi=mhi,
                                balanced=ba*100,bal_lo=balo,bal_hi=bahi,boot_defined=int(np.isfinite(baboot).sum()),ties=int((sign==0).sum()),
                                units_above=int((u>.50000001).sum()),units_below=int((u<.49999999).sum()),
                                omit_min=100*(u.sum()-u.max())/(n-1) if n>1 else np.nan,omit_max=100*(u.sum()-u.min())/(n-1) if n>1 else np.nan,
                                p=nullcheck(u,g)))
    scores=pd.DataFrame(output)
    counts=pd.DataFrame(numrows)
    scores['p_holm']=np.nan
    for _,v in scores[(scores.dataset!='VitalDB')].groupby(['condition','cohort','gate']):
        # retain the full 20-test family, including empty cells as untestable
        valid=v.dropna(subset=['p']).sort_values('p')
        assert len(valid)<=20
        scores.loc[valid.index,'p_holm']=np.minimum(1,np.maximum.accumulate((20-np.arange(len(valid)))*valid.p.to_numpy()))
    for df,tag in [(scores,'conditional_accuracy'),(counts,'joint_counts'),(pd.DataFrame(cells),'by_offset')]:
        df.to_csv(O/(tag+'.csv'),index=False,float_format='%.7f')
    total=counts[counts.dataset!='VitalDB'].groupby(['cohort','frame','condition','gate'])[['available_pairs','total','pat_no','corr_zero','joint','unique_pairs','every_offset','units']].sum()
    total.to_csv(O/'external_counts.csv')
    ex=scores[scores.dataset!='VitalDB'].groupby(['cohort','frame','condition','gate','model'])
    macro=ex[['accuracy','equal_pair_in_unit','majority','balanced']].mean()
    macro['cohorts']=ex.size()
    macro['cohorts_with_both_labels']=ex.balanced.count()
    macro.to_csv(O/'equal_cohort.csv',float_format='%.7f')
    a=scores[(scores.gate=='failed')&(scores.cohort=='all')&scores.condition.isin(['original','grid'])]
    print(a[['dataset','condition','frame','unique_pairs','joint','units','model','accuracy','lo','hi','majority','balanced','p','p_holm']].round(3).to_string(index=False))
    print(total.reset_index().query('gate=="failed"').to_string(index=False))
if __name__=='__main__':calc(read())

