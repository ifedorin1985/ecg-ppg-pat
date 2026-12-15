"""Additional source-only offset diagnostic. Reuse the exact VitalDB preprocessing on every monitor."""
from evaluate import *
from stats import get, REPORT, DATASETS
@torch.inference_mode()
def run():
    d,x=external()
    x=move(x,71,71)
    v=get(d)
    frozen={}
    for method in ['relation','aug','center','relative','relative_nce']:
        sc=[]
        for seed in SEEDS:
            net,_=load(method,seed)
            raw=predict(net,x).numpy()
            file=np.load(LOCAL/f'{method}_{seed}.npz')
            if method not in ('relation','aug'):assert np.max(abs(raw-file['plain']))<1e-4
            sc.append(raw)
        avg=np.mean(np.asarray(sc,dtype='d'),axis=0)
        correct=np.where(avg==0,.5,(avg>0)==d.up.values)
        if method not in ('relation','aug'):assert np.array_equal(correct,v[method].accuracy.values)
        frozen[method]=correct
    rows=[]
    rng=np.random.default_rng(211)
    for tag,group in [('matched',d[d.timing]),('mover_all',d[d.dataset.isin(['SIS','EPIC'])])]:
        for src in DATASETS:
            g=group[group.dataset==src]
            if not len(g):continue
            n=g.subject.nunique()
            ix=rng.integers(n,size=(20000,n))
            def aggregate(vals):
                return pd.Series(np.asarray(vals)[g.index],index=g.index).groupby(g.subject).mean().values*100
            frozen_aug=aggregate(frozen['aug'])
            for method in ['relation','aug','center','relative','relative_nce','fusion','analytic']:
                a=aggregate(frozen[method] if method in frozen else v[method].accuracy)
                b=aggregate(v[method].accuracy)
                c=aggregate(v[method].no_offset)
                lo,hi=np.quantile((a-frozen_aug)[ix].mean(1),[.025,.975])
                rows.append(dict(sample=tag,dataset=src,method=method,n=n,pairs=len(g),target_corrected=b.mean(),frozen_source=a.mean(),uncorrected=c.mean(),vs_source_aug=(a-frozen_aug).mean(),lo=lo,hi=hi))
    t=pd.DataFrame(rows)
    t.to_csv(REPORT/'transfer_percent.csv',index=False,float_format='%.5f')
    print(t.query('sample=="matched"').pivot(index='method',columns='dataset',values='frozen_source').round(2).to_string())
if __name__=='__main__':run()
