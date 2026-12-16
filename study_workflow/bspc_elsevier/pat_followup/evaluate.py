"""Evaluate frozen PPG models and PAT confidence with whole-recording bootstrap."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

HERE=Path(__file__).resolve().parent
TARGET=1931/3001
DRAWS=10000
PPG=[f'ppg{k}' for k in range(18)]

def signed_correct(s,y):
    return .5+.5*np.sign(s)*(2*y-1)

def features(q, cols):
    return q[cols].fillna(0).to_numpy()

def ppg_scores(d):
    d['amp']=signed_correct(d.ppg0.fillna(0),d.up)
    training=d[d.site.eq('VitalDB')]
    for tag,cols in [('ppg_amp_rate',PPG[:2]),('ppg_shape',PPG[2:]),('ppg_full',PPG)]:
        x=features(training,cols)
        y=training.up.to_numpy()
        model=make_pipeline(StandardScaler(),LogisticRegression(C=1,fit_intercept=False))
        model.fit(np.concatenate((x,-x)),np.r_[y,1-y])
        d[tag]=signed_correct(model.decision_function(features(d,cols)),d.up)

def bootstrap(q, variants, contrasts=()):
    names=list(variants)
    correct=q.assign(**{f'h{i}':w*c.fillna(0) for i,(w,c) in enumerate(variants.values())})
    for i,(w,_) in enumerate(variants.values()):
        correct[f'w{i}']=w
    width=len(names)
    hits=np.zeros((DRAWS,width))
    count=hits.copy()
    n=np.zeros(DRAWS)
    rng=np.random.default_rng(20261216)
    for _,g in correct.groupby('site'):
        cols=[f'h{i}' for i in range(width)]+[f'w{i}' for i in range(width)]
        sums=g.groupby('unit')[cols].sum().to_numpy()
        sizes=g.groupby('unit').size().to_numpy()
        k=len(sizes)
        draw=rng.multinomial(k,np.full(k,1/k),size=DRAWS)
        hits+=draw@sums[:,:width]
        count+=draw@sums[:,width:]
        n+=draw@sizes
    def ratio(a,b):
        return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b>0)
    def ci(x):
        finite=x[np.isfinite(x)]
        return np.quantile(finite,[.025,.975])*100 if len(finite) and q.unit.nunique()>1 else (np.nan,np.nan)
    acc=ratio(hits,count)
    coverage=count/n[:,None]
    ans=[]
    values={}
    for i,name in enumerate(names):
        w,c=variants[name]
        estimate=(w*c.fillna(0)).sum()/w.sum() if w.sum()>0 else np.nan
        values[name]=estimate
        lo,hi=ci(acc[:,i])
        clo,chi=ci(coverage[:,i])
        ans.append(dict(method=name,pairs=len(q),units=q.unit.nunique(),answered=w.sum(),
                        answering_units=q.loc[w>0,'unit'].nunique(),accuracy=100*estimate,lo=lo,hi=hi,
                        coverage=100*w.mean(),coverage_lo=clo,coverage_hi=chi))
    for a,b in contrasts:
        lo,hi=ci(acc[:,names.index(a)]-acc[:,names.index(b)])
        ans.append(dict(method=a+' minus '+b,pairs=len(q),units=q.unit.nunique(),
                        accuracy=100*(values[a]-values[b]),lo=lo,hi=hi))
    return ans

def top(scores,n):
    good=scores.dropna()
    w=pd.Series(0.,index=scores.index)
    if n<=0 or good.empty:
        return w
    if n>=len(good):
        w.loc[good.index]=1
        return w
    k=good.nlargest(int(np.ceil(n))).iloc[-1]
    w.loc[good[good>k].index]=1
    tied=good[good==k].index
    w.loc[tied]=(n-w.sum())/len(tied)
    return w

def frozen(scores):
    good=scores.dropna().sort_values(ascending=False)
    if good.empty:
        return np.inf
    # Use complete ties and choose the closest attainable coverage.
    gates=good.value_counts().sort_index(ascending=False).cumsum()
    return float((gates-len(scores)*TARGET).abs().idxmin())

def collect(d):
    out=[];diagnostics=[];curve=[];sensitivity=[]
    ppg_scores(d)
    d=d[d.eligible].copy()
    assert np.all(d['corr'] >= .995)
    d['abs']=d.delay.abs().where(d.decide)
    d['spread']=d['abs']/d.live_spread.clip(lower=2)
    # Common scoring support permits a fair comparison of the two confidence scores.
    d['abs_common']=d['abs'].where(d.spread.notna())
    original=d[d.site.eq('VitalDB')]
    thresholds={key:frozen(original[key]) for key in ('abs_common','spread')}
    print('VitalDB eligible / decisive / common and thresholds',
          len(original),original.decide.sum(),original.spread.notna().sum(),thresholds,flush=True)
    ext=d[~d.site.eq('VitalDB')]
    assert len(ext)==3001 and ext.record_decide.sum()==1931 and ext.decide.sum()==2396
    assert ext.loc[ext.record_decide,'record_PAT'].sum()==1482 and ext.loc[ext.decide,'PAT'].sum()==1765
    scopes=[('VitalDB',original),('External',ext),('Raw replay',ext[ext.exact]),
            ('100 Hz replay',ext[~ext.exact]),*ext.groupby('site')]
    for scope,q in scopes:
        if q.empty:
            continue
        ones=pd.Series(1.,index=q.index)
        v={'record PAT':(q.record_decide.astype(float),q.record_PAT),
           'live PAT':(q.decide.astype(float),q.PAT),
           'amplitude':(ones,q.amp),'PPG amplitude + pulse rate':(ones,q.ppg_amp_rate),
           'PPG shape':(ones,q.ppg_shape),'PPG full':(ones,q.ppg_full)}
        for name in ('amp','ppg_full'):
            v[name+' on record PAT support']=(q.record_decide.astype(float),q[name])
            v[name+' on live PAT support']=(q.decide.astype(float),q[name])
        n=min(round(len(q)*TARGET),q.spread.notna().sum())
        for key,k in [('abs_common','absolute change'),('spread','spread score')]:
            v[k+' VitalDB threshold']=(q[key].ge(thresholds[key]).astype(float),q.PAT)
            v[k+' matched coverage']=(top(q[key],n),q.PAT)
        comps=[('spread score matched coverage','absolute change matched coverage'),
               ('spread score matched coverage','record PAT'),
               ('ppg_full on record PAT support','record PAT'),
               ('ppg_full on live PAT support','live PAT')]
        out.extend(dict(scope=scope,**row) for row in bootstrap(q,v,comps))
        print(scope, 'PPG feature availability', int(q[PPG].notna().all(axis=1).sum()), '/',len(q),flush=True)
        for method,key in [('absolute change','abs_common'),('spread score','spread')]:
            for j in np.unique(np.r_[np.arange(.05,1,.025),TARGET]):
                w=top(q[key],j*len(q))
                if w.sum()+1e-6<j*len(q):
                    continue
                curve.append(dict(scope=scope,method=method,coverage=100*w.mean(),
                                  accuracy=100*(w*q.PAT.fillna(0)).sum()/w.sum()))
        for k,dep,decisive in [('record','record_PAT','record_decide'),('live','PAT','decide')]:
            pat=q[q[decisive]]
            replay=pat[f'{k}_replay'].notna()
            correct=signed_correct(-pat[f'{k}_replay'],pat.up)
            agree=(pat[dep]==correct)&replay
            for label,sel in [('all',pd.Series(True,index=pat.index)),
                              ('PAT/RR < 0.8',pat[f'{k}_ratio']<.8),
                              ('0.8 <= PAT/RR < 1',pat[f'{k}_ratio'].between(.8,1,inclusive='left')),
                              ('PAT/RR >= 1',pat[f'{k}_ratio']>=1),
                              ('intervening R',pat[f'{k}_cross']>0),
                              ('duplicate optical upstroke',pat[f'{k}_duplicate']>0)]:
                sub=pat[sel]
                if sub.empty:
                    continue
                weights=pd.Series(1.,index=sub.index)
                stats=bootstrap(sub,{'PAT':(weights,sub[dep])})[0]
                diagnostics.append(dict(scope=scope,start=k,stratum=label,pairs=len(sub),
                        units=sub.unit.nunique(),replayed=int(replay[sel].sum()),
                        replay_agree=int(agree[sel].sum()),accuracy=stats['accuracy'],
                        lo=stats['lo'],hi=stats['hi']))
        if scope!='VitalDB':
            for cutoff in (.995,.9975,.999):
                sub=q[q['corr']>=cutoff]
                if sub.empty:
                    continue
                ones_sub=pd.Series(1.,index=sub.index)
                arms={'record PAT':(sub.record_decide.astype(float),sub.record_PAT),
                      'signal-onset PAT':(sub.decide.astype(float),sub.PAT),
                      'PPG full':(ones_sub,sub.ppg_full),
                      'PPG full on live PAT support':(sub.decide.astype(float),sub.ppg_full)}
                sensitivity.extend(dict(scope=scope,cutoff=cutoff,**row) for row in
                                   bootstrap(sub,arms,[('PPG full on live PAT support','signal-onset PAT')]))
    pd.DataFrame(out).to_csv(HERE/'cohort_results.csv',index=False,float_format='%.6f')
    pd.DataFrame(diagnostics).to_csv(HERE/'beat_audit.csv',index=False,float_format='%.6f')
    pd.DataFrame(curve).to_csv(HERE/'risk_coverage.csv',index=False,float_format='%.6f')
    pd.DataFrame(sensitivity).to_csv(HERE/'matching_sensitivity.csv',index=False,float_format='%.6f')
    pd.DataFrame([thresholds]).to_csv(HERE/'vital_thresholds.csv',index=False)
    print(pd.DataFrame(out).query('scope in ["External","Raw replay","100 Hz replay"]')
         [['scope','method','answered','accuracy','lo','hi','coverage']].round(2).to_string(index=False))

if __name__=='__main__':
    collect(pd.read_csv(HERE/'derived_private.csv'))
