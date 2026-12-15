"""Signal-only test cache for MOVER. Recover the exact selected input pairs and check labels before scoring."""
from core import *
from test_mover import unit, readrows, O
def cache():
    data,_=readrows()
    center=json.loads((O/'offset.json').read_text())['center_ms']
    assert center==330
    pairs=[];features=[]
    for num,((src,key),rows) in enumerate(sorted(data.items()),1):
        u,p,x=unit(rows,key,src,num,center)
        pairs+=p;features+=x
    x=np.asarray(features,dtype='f')
    ref=pd.read_csv(O/'pairs.csv')
    d=pd.DataFrame(pairs)
    pd.testing.assert_frame_equal(d,ref[d.columns],check_dtype=False,rtol=1e-10,atol=1e-10)
    assert len(d)==551 and d.timing.sum()==454 and np.isfinite(x).all()
    print('All MOVER records reproduced, matched original pressure and PAT flags.',flush=True)
    np.save(DIR/'local_mover.npy',x)
def external():
    prior=pd.read_csv(OUT/'relation_logits.csv')
    x=inputs_unrolled(prior)
    meta=prior[['dataset','subject','up','dpat']].copy()
    meta['timing']=True
    mover=pd.read_csv(O/'pairs.csv')
    m=torch.from_numpy(np.load(DIR/'local_mover.npy'))
    external=mover[['source','unit','up','dpat','timing']].rename(columns={'source':'dataset','unit':'subject'})
    d=pd.concat([meta,external],ignore_index=True)
    d['subject']=d.groupby(['dataset','subject'],sort=True).ngroup()+1
    x=torch.cat([x,m],0)
    assert x.shape==(1583,2,2,1000)
    assert d.timing.sum()==1486
    return d,x
if __name__=='__main__':cache()
