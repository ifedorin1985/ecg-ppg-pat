from recover import *
import torch
sys.path.insert(0,str(B/'replicate_bcn'))
import ops,resnet
torch.set_num_threads(3)
models=['analytic','relative','res_relative']
seeds=[71,117,208]
def archive(src,model):
    arr=[]
    for seed in ([0] if model=='analytic' else seeds):
        if src=='bcn':f=B/'scores'/f'bcn_{model}_{seed}.npz'
        elif model.startswith('res_'):f=B/'scores'/f'old_{model}_{seed}.npz'
        else:f=V/'end'/'tmp'/f'{model}_{seed}.npz'
        with np.load(f) as g:arr.append(np.stack([g[k] for k in tags],1))
    return np.mean(np.asarray(arr,dtype=float),axis=0)
def inputs(d):
    x=np.zeros((len(d),2,2,1000),np.float32)
    for (src,c),g in d.groupby(['dataset','case']):
        with np.load(R/f'{src}_{c}.npz') as f:
            times=g[['start','end']].values
            ix=np.searchsorted(f['t'],times)
            assert np.array_equal(f['t'][ix],times)
            x[g.index]=f['x'][ix]
    return x
@torch.inference_mode()
def infer(x):
    base=torch.tensor(x)
    preds=[]
    for m in models:
        tmp=[]
        for seed in ([0] if m=='analytic' else seeds):
            if m=='analytic':net=None
            elif m=='relative':net=ops.load(m,seed)[0]
            else:net=resnet.load_resnet('relative',seed)
            yr=[]
            for k in [None]+G:
                values=[]
                for i in range(0,len(base),96):
                    v=base[i:i+96]
                    if k!=None:v=ops.crop(v,k//10,False)
                    values.append(ops.readout(net,m.removeprefix('res_'),*ops.maps(net,v),71).numpy())
                yr.append(np.concatenate(values))
            tmp.append(np.stack(yr,axis=1))
        preds.append(np.mean(np.array(tmp,dtype=float),axis=0))
        print(m,len(x),flush=True)
    return np.stack(preds,axis=2)
if __name__=='__main__':
    base=keys('mq')
    old=pd.concat([base.iloc[:-1],keys('mover')],ignore_index=True)[['dataset','subject','up','dpat','timing']]
    old.subject=old.groupby(['dataset','subject'],sort=True).ngroup()+1
    pd.testing.assert_frame_equal(old,pd.read_csv(V/'local'/'test_keys.csv'),check_dtype=False,rtol=1e-10,atol=1e-10)
    xold=np.concatenate([inputs(base.iloc[:-1]),np.load(V/'local_mover.npy')],axis=0)
    digest=hashlib.sha256(xold.tobytes()).hexdigest()
    assert digest==json.loads((V/'end'/'verification.json').read_text())['input_sha256']
    pred={}
    for code in ('old','bcn'):
        ar=np.stack([archive(code,m) for m in models],axis=2)
        assert ar.shape==((1583 if code=='old' else 1481),10,3) and np.isfinite(ar).all()
        pred[code]=ar
    assert (T/'extra_input.npy').exists()
    xextra=np.load(T/'extra_input.npy')
    orig=np.load(B/'local_bcn.npy')
    check=np.concatenate([xextra,xold[10:47],xold[-30:],orig[:28]])
    assert len(check)==96
    u=infer(check)
    ref=np.concatenate([pred['old'][10:47],pred['old'][-30:],pred['bcn'][:28]])
    assert np.allclose(u[1:],ref,atol=1e-5,rtol=0) and np.array_equal(np.sign(u[1:]),np.sign(ref))
    print('Cross-check all 3 methods, all 10 conditions, 95 replayed inputs PASS',flush=True)
    np.save(T/'extra_pred.npy',u[:1])
    for src,arr in [('mq',np.concatenate([pred['old'][:1032],u[:1]])),('mover',pred['old'][1032:]),('bcn',pred['bcn'])]:
        np.save(T/(src+'_pred.npy'),arr)
    print('External predictions ready',flush=True)
    np.save(T/'vital_pred.npy',infer(inputs(keys('vital'))))

