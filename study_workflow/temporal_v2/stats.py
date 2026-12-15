from pathlib import Path
import numpy as np
import pandas as pd
import json
BASE=Path(__file__).resolve().parent
LOCAL=BASE/'local'
REPORT=BASE/'report'
REPORT.mkdir(exist_ok=True)
SEEDS=[71,117,208]
MODELS=['fusion','relation','anchor','center','aug','analytic','relative','relative_nce','manual']
DATASETS=['MIMIC','Queensland','EPIC','SIS']
CHECKS=[('center','relation'),('center','anchor'),('center','aug'),('center','fusion'),('center','manual'),('relative','center'),('relative','analytic'),('relative','aug'),('relative','fusion'),('relative','manual'),('relative','relation'),('relative_nce','relative'),('relative_nce','aug'),('relative_nce','fusion'),('relative_nce','manual'),('relative_nce','analytic'),('relative_nce','relation')]
def read(kind):
    paths=[LOCAL/'analytic.npz'] if kind=='analytic' else [LOCAL/f'{kind}_{s}.npz' for s in SEEDS]
    values=[]
    for path in paths:
        with np.load(path) as f:values.append({k:f[k].astype('d') for k in f.files})
    return {k:np.stack([r[k] for r in values]) for k in values[0]}
def get(d):
    y=d.up.to_numpy()
    def correct(s):return np.where(s==0,.5,(s>0)==y).astype('d')
    ans={}
    for kind in MODELS[:-1]:
        v=read(kind)
        acc=lambda k:correct(v[k].mean(0))
        val={'accuracy':acc('plain'),'no_offset':acc('no_offset')}
        if kind!='analytic':
            val.update({f'run_{s}':correct(v['plain'][i]) for i,s in enumerate(SEEDS)})
        for k in [2,5,10]:
            for mode,sign in [('shared',1),('opposite',-1)]:
                val[f'{mode}{10*k}']=(acc(f's{k}_{k*sign}')+acc(f's{-k}_{-k*sign}'))/2
            if kind not in ('relation','aug'):assert np.allclose(val[f'shared{k*10}'],val['accuracy'])
        ans[kind]=pd.DataFrame(val)
    ans['manual']=pd.DataFrame({'accuracy':np.where(d.timing,correct(-d.dpat.to_numpy()),np.nan)})
    return ans
def report(d,v,tag):
    rows=[];tests=[];unit_rows=[]
    rng=np.random.default_rng(211)
    def compare(name,r,c):
        gap=(r-c).values*100
        lo,hi=np.quantile(gap[draws].mean(1),[.025,.975])
        omit=(gap.sum()-gap)/(n-1)
        tests.append(dict(dataset=src,test=name,n=n,pp=gap.mean(),lo=lo,hi=hi,wins=(gap>1e-10).sum(),ties=(abs(gap)<=1e-10).sum(),losses=(gap< -1e-10).sum(),omit_min=omit.min(),omit_max=omit.max()))
    for src in DATASETS:
        group=d[d.dataset==src]
        if not len(group):continue
        n=group.subject.nunique()
        draws=rng.integers(n,size=(20000,n))
        units={}
        for m in MODELS:
            if tag!='matched' and m=='manual':continue
            good=v[m].loc[group.index]
            h=good.groupby(group.subject).mean()
            assert len(h)==n and not h.isnull().values.any()
            units[m]=h
            macro=h.mean()*100
            stats=dict(dataset=src,method=m,n=n,pairs=len(group),pair_weighted=good.accuracy.mean()*100,balanced=good.accuracy.groupby(group.up).mean().mean()*100)
            stats.update(macro.to_dict())
            stats['lo'],stats['hi']=np.quantile(h.accuracy.to_numpy()[draws].mean(1)*100,[.025,.975])
            rows.append(stats)
            u=h.reset_index().copy()
            u['dataset']=src;u['method']=m;u['pairs']=group.groupby('subject').size().values
            unit_rows.append(u)
            if m!='manual':
                compare(m+'_shared50_vs_opposite50',h.shared50,h.opposite50)
                compare(m+'_corrected_vs_raw',h.accuracy,h.no_offset)
        for a,b in CHECKS:
            if b in units:compare(a+'_vs_'+b,units[a].accuracy,units[b].accuracy)
    pd.concat(unit_rows).to_csv(LOCAL/f'{tag}_units.csv',index=False)
    summary=pd.DataFrame(rows);contrasts=pd.DataFrame(tests)
    summary.to_csv(REPORT/f'{tag}_percent.csv',index=False,float_format='%.5f')
    contrasts.to_csv(REPORT/f'{tag}_contrasts_pp.csv',index=False,float_format='%.5f')
    print(tag,summary.pivot(index='method',columns='dataset',values='accuracy').reindex(index=MODELS).dropna(how='all').round(2).to_string(),flush=True)
    return summary
def run():
    d=pd.read_csv(LOCAL/'test_keys.csv')
    v=get(d)
    matched=report(d[d.timing],v,'matched')
    report(d[d.dataset.isin(['EPIC','SIS'])],v,'mover_all')
    ref=pd.read_csv(BASE.parent/'mover'/'report'/'comparison_percent.csv',index_col=0)
    for m in ['fusion','relation','manual','anchor']:
        recovered=matched[matched.method==m].set_index('dataset').accuracy
        assert np.allclose(recovered.loc[ref.index],ref[m],atol=.001)
    logs=[item for p in sorted(LOCAL.glob('*_audit.json')) for item in json.loads(p.read_text())]
    assert len(logs)==21
    (REPORT/'audit.json').write_text(json.dumps(logs,indent=2))
    print('All earlier aggregate results reproduced. Max score error',max(max(row['checks'].values()) for row in logs))
if __name__=='__main__':run()
