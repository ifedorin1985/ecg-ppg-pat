from live_summary import data_live
from scores import read,score,frames,O,pd,np
a=score(read())
b=score(data_live())
assert (b.after<=a.after).all()
rows=[]
for scope,v in frames(a).items():
    for period,z in [('all',v),('after_both',v[b.after.loc[v.index]])]:
        q=b.loc[z.index]
        rows.append(dict(scope=scope,period=period,n=len(q),units=q.unit.nunique(),same_dir_availability=(z.decide&q.decide).sum(),
                       gained=(~z.decide&q.decide).sum(),gained_units=q.loc[~z.decide&q.decide,'unit'].nunique(),gained_pat=q.loc[~z.decide&q.decide,'PAT'].sum(),gained_cnn=q.loc[~z.decide&q.decide,'CNN'].sum(),gained_res=q.loc[~z.decide&q.decide,'ResNet'].sum(),changed_decisions=(z.decide&q.decide&(z.PAT!=q.PAT)).sum(),lost=(z.decide&~q.decide).sum(),neither=(~z.decide&~q.decide).sum(),
                       measured0=z.measure.sum(),measured_live=q.measure.sum(),decide0=z.decide.sum(),decide_live=q.decide.sum(),
                       pat0=z.PAT.sum()-.5*z.tie.sum(),pat_live=q.PAT.sum()-.5*q.tie.sum(),
                       hybrid0=100*z.hybrid_ResNet.mean(),hybrid_live=100*q.hybrid_ResNet.mean()))
out=pd.DataFrame(rows)
out.to_csv(O/'common.csv',index=False,float_format='%.5f')
print(out.round(3).to_string(index=False))

