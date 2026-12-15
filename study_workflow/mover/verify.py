"""Consistency checks on the frozen, local-only validation."""
from test_mover import *
import hashlib,platform
from contrastive_ppg import waves
from frozen import R,SEEDS,OUT
def verify():
    d=pd.read_csv(O/'pairs.csv')
    f=pd.read_csv(O/'flow.csv')
    s=pd.read_csv(O/'scores.csv')
    assert len(s)==len(d)
    assert d['corr'].min()>=.995 and d.ratio.max()<=1.10
    assert d.dhr.max()<=5 and (d.B_sec-d.A_sec).min()>=60 and d.B_sec.max()<=7190 and d.change.abs().min()>=10
    assert (d.change.gt(0)==d.up).all()
    assert d.dpat.notna().equals(d.timing) and d.manual.notna().equals(d.timing)
    for _,g in d.groupby('unit'):
        times=np.sort(g[['A_sec','B_sec']].values.flatten())
        assert np.diff(times).min()>=10
    weights=json.loads((O/'weights.json').read_text())
    for name,meta in weights.items():assert hashlib.sha256((R/name).read_bytes()).hexdigest()==meta['sha256']
    for src in ('e1','e2','e3','sis'):
        assert int((O/(src+'.complete')).read_text())==2**31
        assert all((O/f'{src}_{i:04}.gzpart').stat().st_size==16777216 for i in range(128))
        rows=[json.loads(x) for x in (O/(src+'.index')).read_text().splitlines()]
        assert [r['num'] for r in rows]==list(range(1,len(rows)+1))
    # Reproduce archived implementation for the normalized median cycle independently.
    checked=0
    for path in sorted(W.glob('*.npz')):
        with np.load(path) as g:
            if len(g['t'])==0:continue
            i=int(g['idx'][0]);z=g['z'][0,0]
        with np.load(DIR/path.name) as rec:
            _,p,_=samples(rec['y'][i:i+1000])
        x=np.median(waves(p),0);x-=x.mean();x/=np.linalg.norm(x)
        assert np.max(abs(x-z))<1e-7
        checked+=1
    m=d[d.timing]
    flags={}
    for name,sub in m.groupby('source'):
        h=sub.groupby('unit')
        flags[name]=dict(units=int(h.ngroups),n=len(sub),up=int(sub.up.sum()),largest=int(h.size().max()),median_change=float(sub.change.abs().median()),median_abs_dpat=float(sub.dpat.abs().median()),n_dpat_over_100=int(sub.dpat.abs().gt(100).sum()),n_ties=int(sub.dpat.eq(0).sum()))
        for metric in ['fusion','relation','manual','shared50','opposite50','anchor']:
            if metric=='manual':a=np.sign(-sub.dpat)*(sub.up*2-1)
            elif metric in ['fusion','relation','anchor']:
                a=np.sign(s.loc[sub.index,[f'{metric}_{seed}' for seed in SEEDS]].mean(axis=1))*(sub.up*2-1)
            else:
                k=5 if metric=='shared50' else -5
                a=sum(np.sign(s.loc[sub.index,[f's{v*5}_{v*k}_{seed}' for seed in SEEDS]].mean(axis=1))*(sub.up*2-1) for v in [-1,1])/2
            assert np.allclose((a+1)/2,sub[metric])
    total=sum(file.stat().st_size for file in Path('.').rglob('*') if file.is_file())
    assert total<15_000_000_000
    checks=dict(archive_prefix_bytes=4*2**31,project_bytes=total,verified_median_cycles=checked,selected=len(d),common=len(m),flags=flags,python=platform.python_version(),torch=torch.__version__,numpy=np.__version__)
    (O/'audit.json').write_text(json.dumps(checks,indent=2))
    print(json.dumps(checks,indent=2))
if __name__=='__main__':verify()
