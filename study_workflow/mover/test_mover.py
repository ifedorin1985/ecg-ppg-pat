"""MOVER held-out direction test; keep EPIC patients and SIS operations separate."""
from offset import readrows, W
from windows import DIR,O,samples,sys,Path,json,F,P,sosfiltfilt,optical,resample_poly,np,Counter
from direction_lag import estimate
from collision_pairs import match
from frozen import score,load,summarize,torch,pd
from functools import lru_cache
@lru_cache(maxsize=5)
def raw(name):
    with np.load(DIR/name) as g:return g['y']
def unit(rows,key,src,num,center):
    # A single chronological episode per person. The first pressure-containing XML
    # defines t0, even if its optical screen fails. Keep at most 120 minutes.
    meta=dict(source=src,unit=num,xml=len(rows),three=sum('three' in r for r in rows),
              physical=sum('raw' in r for r in rows),used_files=0,windows=0,near=0,change=0,timing=0)
    if not meta['physical']:return meta,[],[]
    start=min(r['start'] for r in rows if 'raw' in r)
    end=start
    candidates=[]
    for row in sorted((r for r in rows if 'start' in r and r['start']>=start),key=lambda r:r['start']):
        if row['start']>=start+7200 or row['start']>end+120:break
        end=max(end,row['end']+1)
        if 'raw' not in row:continue
        name=row['raw']
        meta['used_files']+=1
        with np.load(W/name) as g:
            t,idx,hr,pp,amp,z=[g[k] for k in ['t','idx','hr','pp','amp','z']]
        # Re-read the actual XML packet timestamp: missing packets earlier in a
        # file cannot compress time. Resolve whole-second jitter conservatively.
        with np.load(DIR/name) as packets:
            first=np.r_[0,np.cumsum(packets['h'])[:-1]]
            pos=np.searchsorted(first,idx)
            assert np.array_equal(first[pos],idx)
            t=packets['dt'][pos]
        for l,stamp in enumerate(t):
            if stamp+10>start+7200:continue
            candidates.append((stamp-start,hr[l],pp[l],amp[l],z[l],name,idx[l]))
    cand=[]
    for row in sorted(candidates,key=lambda r:r[0]):
        if not cand or row[0]-cand[-1][0]>=10:cand.append(row)
    meta['windows']=len(cand)
    if len(cand)<2:return meta,[],[]
    t,h,p,a,z=[np.asarray(arr) for arr in list(zip(*cand))[:5]]
    i,j=np.triu_indices(len(t),1)
    ok=(t[j]-t[i]>=60)&(abs(h[i]-h[j])<=5)
    i,j=i[ok],j[ok]
    corr=(z[:,0]@z[:,0].T)[i,j]
    ratio=np.maximum(a[i],a[j])/np.minimum(a[i],a[j])
    near=(corr>=.995)&(ratio<=1.10)
    order=np.random.default_rng(3721+int(key[:8],16)).permutation(len(i))
    keep=list(match(i,j,order[near[order]]))
    assert len(set(i[keep])|set(j[keep]))==2*len(keep)
    meta['near']=len(keep)
    labels=[];x=[]
    for k in keep:
        diff=p[j[k]]-p[i[k]]
        if abs(diff[0])<10 or (np.sign(diff[0])*diff[1:]).min()<8:continue
        meta['change']+=1
        pat=[];xy=[]
        for l in (i[k],j[k]):
            name,idx=cand[l][-2:]
            e,b,_=samples(raw(name)[idx:idx+1000])
            pat.append(estimate(e,optical(b)[1],center//2))
            feat=[]
            for filt,signal in [(F,e),(P,b)]:
                v=resample_poly(sosfiltfilt(filt,signal.astype(float)),1,5)
                v=(v-v.mean())/v.std().clip(1e-8)
                feat.append(v.clip(-6,6))
            xy.append(feat)
        pat=np.asarray(pat)
        valid=np.isfinite(pat).all() and pat[:,2:].max()<=20
        meta['timing']+=int(valid)
        labels.append(dict(source=src,unit=num,A_sec=t[i[k]],B_sec=t[j[k]],corr=float(corr[k]),ratio=float(ratio[k]),
                           dhr=float(abs(h[j[k]]-h[i[k]])),change=float(diff[0]),up=bool(diff[0]>0),timing=bool(valid),
                           dpat=float(pat[1,0]-pat[0,0]) if valid else np.nan))
        x.append(xy)
    return meta,labels,x
def report(df,tag):
    metrics=['fusion','relation','manual','shared20','opposite20','shared50','opposite50','shared100','opposite100','anchor','anchor_shared50','anchor_opposite50']
    if tag=='all':metrics.remove('manual')
    results=[];byunit=[];diffs=[]
    rng=np.random.default_rng(211)
    for src,d in df.groupby('source'):
        h=d.groupby('unit')[metrics].mean()
        n=len(h)
        sub=h.copy()
        sub['pairs']=d.groupby('unit').size()
        sub['up']=d.groupby('unit').up.sum()
        sub['source']=src
        byunit.append(sub.reset_index())
        ix=rng.integers(n,size=(20000,n))
        for m in metrics:
            v=h[m].values
            lo,hi=np.quantile(v[ix].mean(1),[.025,.975]) if n>=2 else (np.nan,np.nan)
            results.append(dict(source=src,units=n,pairs=len(d),metric=m,macro=v.mean(),micro=d[m].mean(),lo=lo,hi=hi))
        for a,b in [('relation','fusion'),('relation','manual'),('relation','shared50'),('relation','opposite50'),('shared50','opposite50'),('anchor','relation')]:
            if b not in metrics:continue
            v=(h[a]-h[b]).values
            lo,hi=np.quantile(v[ix].mean(1),[.025,.975]) if n>=2 else (np.nan,np.nan)
            diffs.append(dict(source=src,contrast=a+'-'+b,delta=v.mean(),lo=lo,hi=hi,win=int((v>1e-10).sum()),tie=int((abs(v)<=1e-10).sum()),loss=int((v< -1e-10).sum())))
        print(tag,src,'units',n,'pairs',len(d),'macro',h.mean().round(4).to_dict())
    if byunit:pd.concat(byunit).to_csv(O/f'{tag}_units.csv',index=False)
    pd.DataFrame(results).to_csv(O/f'{tag}_summary.csv',index=False)
    pd.DataFrame(diffs).to_csv(O/f'{tag}_contrasts.csv',index=False)
def test():
    center=json.loads((O/'offset.json').read_text())['center_ms']
    assert center%10==0
    data,stats=readrows()
    flow=[];pairs=[];features=[]
    for num,((src,key),rows) in enumerate(sorted(data.items()),1):
        u,p,x=unit(rows,key,src,num,center)
        flow.append(u);pairs+=p;features+=x
    f=pd.DataFrame(flow)
    f.to_csv(O/'flow.csv',index=False)
    print('unmatched XML',dict(stats))
    print('counts',f.groupby('source').sum().drop(columns='unit').to_string())
    print('units',f.drop(columns='unit').groupby('source').agg(lambda v:(v>0).sum()).to_string(),flush=True)
    if not pairs:raise RuntimeError('zero verified changes')
    d=pd.DataFrame(pairs)
    x=torch.tensor(np.asarray(features,dtype='f'))
    assert np.isfinite(x.numpy()).all() and x.shape[1:]==(2,2,1000)
    x[:,:,0]=x[:,:,0].roll(center//10,-1)
    scores=score(load(),x)
    out=summarize(d,scores)
    out.loc[~out.timing,'manual']=np.nan
    out.to_csv(O/'pairs.csv',index=False)
    scores.to_csv(O/'scores.csv',index=False)
    report(out,'all')
    report(out[out.timing],'common')
    assert f.timing.sum()==out.timing.sum() and f.change.sum()==len(out)
if __name__=='__main__':test()

