"""Frozen inference using the existing decision rules. No access to outcomes in the model."""
from pathlib import Path
import numpy as np,pandas as pd,json,sys,hashlib,time
import torch
V=Path(__file__).resolve().parent
P=V.parent/'temporal_v2'
sys.path[:0]=[str(P/'end'),str(P)]
from run_final import LAGS, maps, readout, crop
from external import external
from evaluate import load, OFF, SEEDS
from resnet import load_resnet
import torch
torch.set_num_threads(3)
O=V/'scores';O.mkdir(exist_ok=True)
SMALL=['relative','aug','analytic','fusion','relative_nce']
BOTH=['res_relative','res_aug']
def data_for(site):
    if site=='old':
        d,x=external()
        refs=torch.tensor(d.dataset.map(OFF).to_numpy(),dtype=torch.long)
    else:
        d=pd.read_csv(V/'local_bcn.csv')
        x=torch.from_numpy(np.load(V/'local_bcn.npy'))
        assert len(d)==len(x)
        refs=torch.full((len(x),),json.loads((V/'screen_summary.json').read_text())['center_ms']//10,dtype=torch.long)
    return d,x,refs
@torch.inference_mode()
def run_model(tag,seed,x,refs,site):
    f=O/f'{site}_{tag}_{seed}.npz'
    report=O/f'{site}_{tag}_{seed}.json'
    if f.exists() and report.exists():return
    k=tag.replace('res_','')
    if tag.startswith('res_'):
        net=load_resnet(k,seed)
        params=sum(p.numel() for p in net.parameters())
        assert params==3368
        digest=hashlib.sha256((V/'resweights'/f'{k}_{seed}.pt').read_bytes()).hexdigest()
    elif k=='analytic':net=None;digest='analytic'
    else:
        net,digest=load(k,seed)
        prior=json.loads((P/'local'/f'{k}_audit.json').read_text())
        assert next(a['sha256'] for a in prior if a['seed']==seed)==digest
    s=time.monotonic()
    out={};diff={}
    conditions=[('original',0,False)]+[(str(10*m),m,False) for m in LAGS]+[('oppA',5,True),('oppB',-5,True)]
    for name,m,opposite in conditions:
        batches=[];adj=[]
        for j in range(0,len(x),96):
            v=x[j:j+96]
            if name!='original':v=crop(v,m,opposite)
            base,cc=maps(net,v)
            z=readout(net,k,base,cc,71)
            batches.append(z)
            if k=='aug':adj.append(readout(net,k,base,cc,refs[j:j+len(v)]))
            if j==0 and name in ('original','0','oppB','400'):
                inv=readout(net,k,*maps(net,v.flip(1)),71)
                diff[name+'_antisymmetry']=float((z+inv).abs().max())
                if k!='aug':diff[name+'_reference']=float((z-readout(net,k,base,cc,0)).abs().max())
                if net is not None and (name=='original' or tag.startswith('res_')):
                    shifted=v.clone()
                    shifted[:,:,0]=v[:,:,0].roll(71,-1)
                    diff[name+'_forward']=float((z-net(shifted)).abs().max())
        out[name]=torch.cat(batches).numpy()
        if adj:out['cal_'+name]=torch.cat(adj).numpy()
    assert max(diff.values())<1e-3,(tag,seed,diff)
    assert all(np.isfinite(v).all() for v in out.values())
    np.savez(f,**out)
    report.write_text(json.dumps(dict(model=tag,seed=seed,site=site,count=len(x),sha=digest,checks=diff)))
    print('complete',site,tag,seed,len(x),round(time.monotonic()-s,1),'s',flush=True)
def run(site,tags):
    d,x,refs=data_for(site)
    assert torch.isfinite(x).all()
    for tag in tags:
        for seed in ([0] if tag=='analytic' else SEEDS):
            if tag.startswith('res_'):
                path=V/'resweights'/f"{tag[4:]}_{seed}.pt"
                for _ in range(90):
                    if path.exists() and path.stat().st_size>15000:break
                    time.sleep(2)
            run_model(tag,seed,x,refs,site)
if __name__=='__main__':
    run(sys.argv[1],sys.argv[2:] or (BOTH if sys.argv[1]=='old' else SMALL+BOTH))
