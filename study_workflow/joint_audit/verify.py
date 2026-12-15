"""Independent reduction and paired coverage check, using existing predictions."""
from estimate import *
import math
def verify():
    info=read()
    df=pd.read_csv(O/'conditional_accuracy.csv')
    meta=pd.read_csv(O/'joint_counts.csv')
    lines=[];rec=[];recovered=[];tests=[];rows=[]
    for ds,(d,log,dp) in info.items():
        for origin,j in [('local',0),('source',1)]:
            for condition,ks in [('original',[0]),('grid',range(1,10))]:
                m=(~np.isfinite(dp[:,ks,j]))&(log[:,ks,0]==0)
                k=np.array(ks,dtype=int)
                i,ii=np.where(m)
                mask=(meta.dataset==ds)&(meta.frame==origin)&(meta.condition==condition)&(meta.gate=='failed')&(meta.cohort=='all')
                b=meta[mask].iloc[0]
                assert b.unique_pairs==len(set(i.tolist())) and b.joint==len(i)
                if not len(i):continue
                o=k[ii];z=log[i,o,1:]
                s=pd.DataFrame(dict(dataset=ds,condition=condition,frame=origin,unit=d.subject.to_numpy()[i],pair=i,y=d.up.to_numpy()[i].astype(int),lag=dp[i,o,0]))
                assert (z!=0).all()
                for col,model in enumerate(models):
                    s[model]=(s.y.values==(z[:,col]>0)).astype(float)
                    sc=df[(df.dataset==ds)&(df.frame==origin)&(df.condition==condition)&(df.gate=='failed')&(df.cohort=='all')&(df.model==model)].iloc[0]
                    assert abs(s.groupby('unit')[model].mean().mean()*100-sc.accuracy)<1e-5
                    assert abs(s.groupby(['unit','pair'])[model].mean().groupby(level=0).mean().mean()*100-sc.equal_pair_in_unit)<1e-5
                if ds=='VitalDB':continue
                h=s.groupby('unit')[['CNN','ResNet1D','y']].mean()
                for mdl in models:
                    lines.append(dict(dataset=ds,frame=origin,condition=condition,model=mdl,correct=int(s[mdl].sum()),total=len(s),records=len(h),up=int(s.y.sum()),accuracy=h[mdl].mean()*100,maj=max(h.y.mean(),1-h.y.mean())*100))
                rows.append(s)
                if origin=='source':
                    yes=s[s.lag.notna()].copy()
                    if len(yes):
                        yes['recentered']=np.where(yes.lag==0,.5,yes.y==(yes.lag<0))
                        u=yes.groupby('unit')[['CNN','ResNet1D','recentered']].mean()
                        r=dict(dataset=ds,condition=condition,failures=len(s),pat_after=len(yes),nonzero_after=int((yes.lag!=0).sum()),units=len(u),cnn=u.CNN.mean()*100,resnet=u.ResNet1D.mean()*100,pat=u.recentered.mean()*100)
                        rec.append(r)
    lk=pd.concat(rows,ignore_index=True)
    reg=pd.DataFrame(lines)
    reg.to_csv(O/'verified_counts.csv',index=False,float_format='%.6f')
    re=pd.DataFrame(rec)
    re.to_csv(O/'local_recovery.csv',index=False,float_format='%.6f')
    assert re[re.condition=='original'].pat_after.sum()==489
    for (condition,frame),x in lk.groupby(['condition','frame']):
        us=x.groupby(['dataset','unit'])[['CNN','ResNet1D','y']].mean()
        for mdl in models:
            v=us[mdl]; ds=v.groupby(level=0).mean()
            un=us.y.mean()
            tests.append(dict(condition=condition,frame=frame,model=mdl,correct=int(x[mdl].sum()),total=len(x),up=x.y.sum(),pairs=x.groupby(['dataset','pair']).ngroups,units=len(v),pairs_pct=x[mdl].mean()*100,units_pct=v.mean()*100,cohorts_pct=ds.mean()*100,cohorts_no_Queensland=ds.drop('Queensland',errors='ignore').mean()*100,majority_raw=max(x.y.mean(),1-x.y.mean())*100))
    joined=pd.DataFrame(tests)
    joined.to_csv(O/'weighting.csv',index=False,float_format='%.6f')
    print(re[re.condition=='original'].round(2).to_string(index=False));print(joined.round(2).to_string(index=False))
    print(reg.query("condition=='original' and frame=='source'").round(2).to_string(index=False))
    print('All counts and participant-balanced and pair-within-unit estimates reproduced.')
    q=df[(df.cohort=='all')&(df.gate=='failed')&(df.condition=='original')&(df.frame=='source')][['dataset','model','accuracy','lo','hi','up','balanced','bal_lo','bal_hi','p','p_holm']]
    print(q.round(3).to_string(index=False))
if __name__=='__main__':verify()

