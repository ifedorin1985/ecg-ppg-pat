"""Only forward passes. Run from project root with python -B temporal_v2/end/run_final.py"""
from pathlib import Path
import sys
import time
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
D=Path(__file__).resolve().parent
P=D.parent
sys.path.insert(0,str(P))
from external import external
from evaluate import load, OFF, SEEDS
from relative import relative_lags,relative_head
from analytic import direction
torch.set_num_threads(3)
hashfile=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert hashfile(D/'01_plan.md').upper()=='F97BFB3372E5A4D705EB056F2A4887E58FE888FED6DC0D913BFFA24EC6784E1A'
LAGS=[0,-5,5,-10,10,-20,20,-40,40]
METHODS=['relative','aug','fusion','analytic','relative_nce']
def crop(x,k,opposite=False):
    # 100 Hz. The same PPG crop is used for every condition. No wrap when sampling ECG.
    n=len(x)
    u=x[:,:,:,100:900].clone()
    for side in (0,1):
        start=100-(-k if opposite and side else k)
        assert 0<=start<=200
        u[:,side,0]=x[:,side,0,start:start+800]
    return u
def maps(net,x):
    n=len(x);T=x.shape[-1]
    e,p=x.flatten(0,1).unbind(1)
    if net is None:
        z=torch.stack([e.abs(),(p-p.roll(1,-1)).clamp(min=0)],dim=1)
        a,b=F.normalize(z-z.mean(-1,keepdim=True),dim=-1).chunk(2,1)
        c=torch.fft.irfft(torch.fft.rfft(a).conj()*torch.fft.rfft(b),n=T)
        return None,c.reshape(n,2,1,T)
    z=net.enc(torch.stack([e,e.abs(),p,5*(p-p.roll(1,-1))],1))
    mu=z.mean(-1);sd=z.std(-1,unbiased=False)
    pooled=torch.cat([mu,sd],1).reshape(n,2,-1)
    base=net.head((pooled[:,1]-pooled[:,0])*10).flatten()
    if not net.rel:return base,None
    a,b=((z-mu[...,None])/(sd[...,None]+1e-5)).chunk(2,1)
    cc=torch.fft.irfft(torch.fft.rfft(a).conj()*torch.fft.rfft(b),n=T)/T
    return base,cc.reshape(n,2,4,T)
def readout(net,kind,base,cc,k):
    if kind=='fusion':return base
    if isinstance(k,int):c=cc.roll(-k,-1)
    else:
        # Fixed lag reference for each sample. Only used for the target-corrected diagnostic.
        ix=(k[:,None]+torch.arange(cc.shape[-1]))%cc.shape[-1]
        c=cc.gather(3,ix[:,None,None,:].expand(-1,2,cc.shape[2],-1))
    if kind=='analytic':return direction(relative_lags(c))
    if kind.startswith('relative'):return relative_head(net,base,relative_lags(c))
    assert kind=='aug'
    q=F.softmax(12*torch.cat((c[...,-20:],c[...,:21]),-1),dim=-1).reshape(len(base),2,-1)
    v=5*(q[:,1]-q[:,0])
    return base+((net.lag(v)-net.lag(-v))/2).flatten()
@torch.inference_mode()
def process(kind,seed,x,refs):
    net,digest=load(kind,seed) if seed else (None,None)
    if seed:
        prior=json.loads((P/'local'/f'{kind}_audit.json').read_text())
        assert next(a['sha256'] for a in prior if a['seed']==seed)==digest
    outputs={}; diffs={}
    for key,k,opp in [('original',0,False)]+[(str(10*k),k,False) for k in LAGS]+[('oppA',5,True),('oppB',-5,True)]:
        got=[];extra=[]
        for j in range(0,len(x),96):
            v=x[j:j+96]
            if key!='original':v=crop(v,k,opp)
            base,cc=maps(net,v)
            prediction=readout(net,kind,base,cc,71)
            got.append(prediction)
            if kind=='aug':extra.append(readout(net,kind,base,cc,refs[j:j+len(v)]))
            if j==0 and key in ['original','0','400','oppB']:
                swap=readout(net,kind,*maps(net,v.flip(1)),71)
                diffs[key+'_swap']=float((prediction+swap).abs().max())
                if kind!='aug':diffs[key+'_ref']=float((prediction-readout(net,kind,base,cc,0)).abs().max())
                if key=='original' and net is not None:
                    corrected=v.clone()
                    corrected[:,:,0]=v[:,:,0].roll(71,-1)
                    diffs['forward']=float((prediction-net(corrected)).abs().max())
        outputs[key]=torch.cat(got).numpy()
        if extra:outputs['cal_'+key]=torch.cat(extra).numpy()
    old=np.load(P/'local'/(f'{kind}_{seed}.npz' if seed else 'analytic.npz'))
    diffs['archived']=float(abs(old['plain']-outputs['cal_original' if kind=='aug' else 'original']).max())
    assert max(diffs.values())<1e-3,(kind,seed,diffs)
    assert all(np.isfinite(q).all() for q in outputs.values())
    np.savez(D/'tmp'/f'{kind}_{seed}.npz',**outputs)
    return dict(model=kind,seed=seed,sha=digest,max_abs_error=max(diffs.values()),checks=diffs)
def run():
    t0=time.monotonic()
    d,x=external()
    old=pd.read_csv(P/'local'/'test_keys.csv')
    pd.testing.assert_frame_equal(d,old,check_dtype=False,rtol=1e-10,atol=1e-10)
    refs=torch.tensor(d.dataset.map(OFF).to_numpy(),dtype=torch.long)
    assert len(x)==1583 and d.timing.sum()==1486
    logs=[]
    for kind in METHODS:
        for seed in ([0] if kind=='analytic' else SEEDS):
            row=process(kind,seed,x,refs)
            logs.append(row)
            print(kind,seed,round(time.monotonic()-t0,1),'s',row['max_abs_error'],flush=True)
    (D/'verification.json').write_text(json.dumps(dict(plan_hash=hashfile(D/'01_plan.md'),input_sha256=hashlib.sha256(x.numpy().tobytes()).hexdigest(),checks=logs),indent=2))
if __name__=='__main__':run()
