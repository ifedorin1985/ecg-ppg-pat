"""Within-patient similar windows. Draw non-reusing pairs blind to pressure labels."""
import numpy as np
import pandas as pd
from collision_data import CACHE,OUT,jobs

def match(i,j,order):
    used=set()
    for k in order:
        if i[k] in used or j[k] in used:continue
        used.update([i[k],j[k]])
        yield k

def analyze(job,limit):
    source,case,sid=job
    with np.load(CACHE/f'{source}_{case}.npz') as f:
        t,h,p,a,z=[f[k][f['t']<limit] for k in ('t','hr','pp','amp','z')]
    base=dict(dataset=source,case=case,subject=sid,minutes=limit//60,windows=len(t))
    if len(t)<2:return base,[],[]
    i,j=np.triu_indices(len(t),1)
    eligible=(t[j]-t[i]>=60)&(abs(h[i]-h[j])<=5)
    i,j=i[eligible],j[eligible]
    corr=(z[:,0]@z[:,0].T)[i,j]
    ratio=np.maximum(a[i],a[j])/np.minimum(a[i],a[j])
    diff=p[j]-p[i]
    strong=(abs(diff[:,0])>=10)&((np.sign(diff[:,:1])*diff[:,1:]).min(1)>=8)
    strict=(corr>=.998)&(ratio<=1.05)
    near=(corr>=.995)&(ratio<=1.10)
    check=near.copy()
    for part in (1,2):check&=(z[:,part]@z[:,part].T)[i,j]>=.99
    rng=np.random.default_rng(3721+case)
    order=rng.permutation(len(i))
    pairs=[];tests=[]
    for key,flag in [('near',near),('strict',strict),('repeat',check),('other',~near),('balanced',near)]:
        picks=list(match(i,j,order[flag[order]]))
        base[key+'_all']=int(flag.sum())
        base[key+'_all_diff']=int((flag&strong).sum())
        base[key]=len(picks)
        base[key+'_diff']=int(strong[picks].sum())
        if key not in ('near','other','balanced'):continue
        # Select controls after counting pairs. No optical distance is used to pick controls.
        taken=set()
        for k in picks:
            l,r=i[k],j[k]
            pair=dict(dataset=source,case=case,subject=sid,minutes=limit//60,group=key,
                      start=t[l],end=t[r],corr=corr[k],ratio=ratio[k],hr_diff=abs(h[l]-h[r]),
                      pp_start=p[l,0],pp_end=p[r,0],change=strong[k],repeat=check[k])
            if key!='balanced':pairs.append(pair)
            if not strong[k] or {l,r}&taken:continue
            options=[]
            for u,v in ((l,r),(r,l)):
                gap=abs(p[u]-p[v])-abs(p-p[u])
                good=(abs(t-t[u])>=60)&(abs(t-t[v])>=60)&(abs(h-h[u])<=5)&(abs(h-h[v])<=5)
                good&=(gap[:,0]>=8)&(gap[:,1:].min(1)>=5)
                if key=='balanced':
                    good&=(z[:,0]@z[u,0]>=.995)&(np.maximum(a,a[u])/np.minimum(a,a[u])<=1.10)
                for c in np.flatnonzero(good):
                    if c not in taken:options.append((abs(abs(t[u]-t[c])-abs(t[u]-t[v])),u,v,c))
            if not options:continue
            _,u,v,c=min(options)
            taken.update([u,v,c])
            b,d=(v,c) if rng.random()<.5 else (c,v)
            tests.append(dict(**pair,A=t[u],B=t[b],C=t[d],y=b==v,control=t[c],pp_control=p[c,0],
                              control_corr=z[u,0]@z[c,0],control_ratio=max(a[u],a[c])/min(a[u],a[c])))
    return base,pairs,tests

if __name__=='__main__':
    audit=[];pairs=[];tests=[]
    for job in jobs():
        for limit in ([1920] if job[0]=='VitalDB' else [1920,7200]):
            base,p,q=analyze(job,limit)
            audit.append(base);pairs.extend(p);tests.extend(q)
    a=pd.DataFrame(audit).fillna(0)
    a.to_csv(OUT/'collision_counts.csv',index=False)
    pd.DataFrame(pairs).to_csv(OUT/'collision_pairs.csv',index=False)
    tasks=pd.DataFrame(tests)
    tasks.to_csv(OUT/'collision_tests.csv',index=False)
    for key,g in a.groupby(['dataset','minutes']):
        print(key,len(g),g.near.gt(0).sum(),g.near_diff.gt(0).sum(),g[['near','near_diff','strict','strict_diff','repeat','repeat_diff','other','other_diff','near_all','near_all_diff']].sum().to_list())
    print(tasks.groupby(['dataset','minutes','group']).subject.agg(['size','nunique']))
