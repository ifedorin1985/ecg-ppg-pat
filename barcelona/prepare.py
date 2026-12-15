"""Produce paired, normalized windows with a single quality-gated lag reference for Barcelona."""
from screen import *
import pandas as pd
def prepare():
    plan_hash=hashlib.sha256((HERE/'plan.md').read_bytes()).hexdigest()
    assert plan_hash=='62471351385316772caefe9bfa204ba688b27da718eeaeecf930a06a733d9020'
    stats=pd.DataFrame([json.loads((C/(r['session_id']+'.json')).read_text()) for r in sel])
    assert stats.sid.nunique()==len(stats)==400
    assert all(hashlib.sha256((DATA/r['filename']).read_bytes()).hexdigest()==sha['vitals/'+r['filename']] for r in sel)
    centers=stats.center.dropna()
    center=int(np.rint(centers.median()/10))*10
    assert 0<center<1500
    info=dict(plan_sha256=plan_hash,n_records=len(stats),verified_sha256=len(stats),
          center_ms=center,median_ms=float(centers.median()),center_records=len(centers),
          center_q25_q75=centers.quantile([.25,.75]).tolist(),unique_hashes=len(set(sha['vitals/'+r['filename']] for r in sel)))
    print('reference',info,flush=True)
    (HERE/'reference.json').write_text(json.dumps(info,indent=2))
    allx=[];key=[]
    stats['timing']=0
    for i,row in stats.iterrows():
        if not int(row.change):continue
        with np.load(C/f'{int(row.sid)}.npz') as g:
            e,p,t,delta,ratio,corr,dhr=[g[k] for k in ('e','p','t','delta','ratio','corr','dhr')]
        assert len(e)==row.change and len(set(t.flatten()))==2*len(e)
        assert np.min(np.diff(t))>=60 and corr.min()>=.995 and ratio.max()<=1.1 and dhr.max()<=5
        assert abs(delta[:,0]).min()>=10 and (np.sign(delta[:,:1])*delta[:,1:]).min()>=8
        for l in range(len(e)):
            pat=np.array([estimate(e[l,q],optical(p[l,q])[1],center//2) for q in (0,1)])
            good=np.isfinite(pat).all() and pat[:,2:].max()<=20
            key.append(dict(dataset='Barcelona',subject=int(row.sid),up=bool(delta[l,0]>0),timing=bool(good),dpat=float(pat[1,0]-pat[0,0]) if good else np.nan))
            stats.loc[i,'timing']+=int(good)
        parts=[]
        for filt,raw in [(F,e),(P,p)]:
            v=resample_poly(sosfiltfilt(filt,raw.astype(float),axis=-1),1,5,axis=-1)
            v=(v-v.mean(-1,keepdims=True))/v.std(-1,keepdims=True).clip(1e-8)
            parts.append(v.clip(-6,6))
        allx.append(np.stack(parts,axis=2).astype('f'))
    x=np.concatenate(allx)
    assert x.shape==(len(key),2,2,1000) and np.isfinite(x).all()
    info['flow']={k:dict(recordings=int(stats[k].gt(0).sum()),count=int(stats[k].sum())) for k in ['three','complete','screened','good','near','change','timing','conflict','dup']}
    info['max_pairs_per_timing_record']=int(stats.timing.max())
    info['median_pairs_per_timing_record']=float(stats.timing[stats.timing>0].median())
    info['n_timing_up']=sum(r['timing'] and r['up'] for r in key)
    (HERE/'screen_summary.json').write_text(json.dumps(info,indent=2))
    stats.to_csv(HERE/'local_flow.csv',index=False)
    pd.DataFrame(key).to_csv(HERE/'local_bcn.csv',index=False)
    np.save(HERE/'local_bcn.npy',x)
    print(info,flush=True)
if __name__=='__main__':prepare()
