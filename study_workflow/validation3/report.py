"""Calculate aggregated accuracy and whole-record paired intervals for the frozen extension."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
V=Path(__file__).resolve().parent
P=V.parent/'temporal_v2'
R=V/'results';R.mkdir(exist_ok=True)
GRID=[-400,-200,-100,-50,0,50,100,200,400]
SEEDS=[71,117,208]
METHODS=['aug','relative','res_aug','res_relative','fusion','analytic','relative_nce','aug_target','res_aug_target']
def metrics(site,method,d):
    tag=method.removesuffix('_target')
    prefix='cal_' if method.endswith('_target') else ''
    y=d.up.to_numpy()
    paths=[]
    for seed in ([0] if tag=='analytic' else SEEDS):
        if site=='old' and not tag.startswith('res_'):
            f=P/'end'/'tmp'/f'{tag}_{seed}.npz'
        else:f=V/'scores'/f'{site}_{tag}_{seed}.npz'
        with np.load(f) as q:
            paths.append(np.stack([q[prefix+str(k)] for k in GRID+['original','oppA','oppB']],axis=1))
    z=np.stack(paths).astype('d')
    assert z.shape[1:]==(len(y),12) and np.isfinite(z).all()
    def acc(x):return 50+50*np.sign(x)*(y[:,None]*2-1)
    s=z.mean(0);a=acc(s)
    out=pd.DataFrame({str(k):a[:,j] for j,k in enumerate(GRID)})
    out['stress']=a[:,:9].mean(1)
    out['clean']=a[:,4];out['original']=a[:,9]
    out['flip']=(np.sign(s[:,[0,1,2,3,5,6,7,8]])!=np.sign(s[:,4:5])).mean(1)*100
    out['shared50']=a[:,[3,5]].mean(1);out['opposite50']=a[:,10:12].mean(1)
    if tag!='analytic':
        for i,seed in enumerate(SEEDS):out['seed'+str(seed)]=acc(z[i])[:,:9].mean(1)
    return out
def main(site):
    own=site=='bcn'
    d=pd.read_csv(V/'local_bcn.csv' if own else P/'local'/'test_keys.csv')
    old=pd.read_csv(P/'end'/'accuracy_percent.csv')
    stats={m:metrics(site,m,d) for m in METHODS}
    stats['manual']=pd.DataFrame(dict(original=50-50*np.sign(d.dpat.values)*(d.up.values*2-1)))
    summaries=[];contrasts=[];curves=[];local=[]
    rng=np.random.default_rng(211)
    for sample,h in [('matched',d[d.timing]),('all',d)]:
        for name in (['Barcelona'] if own else ['MIMIC','Queensland','EPIC','SIS']):
            if sample=='all' and name in ['MIMIC','Queensland']:continue
            g=h[h.dataset==name]
            n=g.subject.nunique()
            if not n:continue
            info=dict(dataset=name,sample=sample,units=n,pairs=len(g))
            idx=rng.integers(n,size=(20000,n));hs={}
            def ci(v):
                return np.quantile(np.asarray(v)[idx].mean(1),[.025,.975])
            def compare(a,b,metric,u,v):
                assert u.index.equals(v.index)
                diff=(u-v).values;lo,hi=ci(diff)
                omit=(diff.sum()-diff)/(n-1)
                contrasts.append(dict(**info,first=a,second=b,metric=metric,delta=diff.mean(),lo=lo,hi=hi,
                    higher=(diff>1e-8).sum(),ties=(abs(diff)<=1e-8).sum(),lower=(diff< -1e-8).sum(),omit_min=omit.min(),omit_max=omit.max()))
            for method,vals in stats.items():
                if method=='manual' and sample!='matched':continue
                z=vals.loc[g.index];u=z.groupby(g.subject).mean()
                assert len(u)==n and not u.isna().values.any()
                hs[method]=u
                local.append(u.reset_index().assign(dataset=name,sample=sample,method=method))
                avg=u.mean()
                record=dict(**info,method=method)
                for k in ['stress','clean','original','flip','shared50','opposite50','seed71','seed117','seed208']:
                    if k in avg:record[k]=avg[k]
                for k in ['stress','original','flip']:
                    if k not in u:continue
                    lo,hi=ci(u[k])
                    record[k+'_lo']=lo;record[k+'_hi']=hi;record[k+'_micro']=z[k].mean()
                summaries.append(record)
                if method=='manual':continue
                for k in GRID:curves.append(dict(**info,method=method,ms=k,accuracy=avg[str(k)]))
                compare(method,method,'shared50-opposite50',u.shared50,u.opposite50)
                if not own and not method.startswith('res_'):
                    src=old[(old['sample']==('matched' if sample=='matched' else 'mover_all'))&(old.dataset==name)&(old.method==method)].iloc[0]
                    for k in ['stress','clean','original','flip','shared50','opposite50']:
                        assert abs(avg[k]-src[k])<1e-5
            for a,b in [('relative','aug'),('res_relative','res_aug'),('res_relative','relative'),('relative','analytic'),('res_relative','analytic'),('relative','fusion'),('relative_nce','relative'),('relative','aug_target'),('res_relative','res_aug_target'),('res_aug','aug'),('relative','manual'),('res_relative','manual')]:
                if b not in hs:continue
                for k in ['stress','flip','original','clean']:
                    if k in hs[b]:compare(a,b,k,hs[a][k],hs[b][k])
            for metric in ['stress','flip']:
                compare('res_relative-res_aug','relative-aug',metric,hs['res_relative'][metric]-hs['res_aug'][metric],hs['relative'][metric]-hs['aug'][metric])
    df=pd.DataFrame(summaries)
    diff=pd.DataFrame(contrasts)
    for obj,file in [(df,'accuracy'),(diff,'contrast'),(pd.DataFrame(curves),'curves')]:
        obj.to_csv(R/f'{site}_{file}.csv',index=False,float_format='%.6f')
    pd.concat(local).to_csv(V/f'local_{site}_units.csv',index=False)
    print(df.query("sample=='matched'").pivot(index='method',columns='dataset',values='stress').round(2).to_string())
    print(diff[(diff['sample']=='matched')&diff['second'].isin(['aug','res_aug'])&diff['first'].isin(['relative','res_relative'])&diff.metric.isin(['stress','flip'])].round(2).to_string(index=False))
if __name__=='__main__':main(sys.argv[1])
