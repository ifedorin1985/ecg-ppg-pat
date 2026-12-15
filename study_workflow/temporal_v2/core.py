"""VitalDB only for optimization. All new encoders consume raw unrolled ECG and PPG."""
import sys, time, hashlib, json, os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch import nn
DIR=Path(__file__).resolve().parent
ROOT=DIR.parent
sys.path[:0]=[str(ROOT/'mover'),str(ROOT/'analysis'/'outputs')]
from relation_train import Model,SEEDS,OUT,R,data
from frozen import features,head,move
torch.set_num_threads(int(os.getenv('V2_THREADS','3')))
torch.use_deterministic_algorithms(True)
WEIGHTS=DIR/'weights'
WEIGHTS.mkdir(exist_ok=True)
def inputs_unrolled(d):
    x=np.empty((len(d),2,2,1000),np.float32)
    for (s,c),g in d.groupby(['dataset','case']):
        with np.load(R/f'{s}_{c}.npz') as r:
            t=g[['start','end']].values
            idx=np.searchsorted(r['t'],t)
            assert np.array_equal(r['t'][idx],t)
            x[g.index]=r['x'][idx]
    assert np.isfinite(x).all()
    return torch.from_numpy(x)
def vital():
    d=data().query('dataset=="VitalDB"').reset_index(drop=True)
    assert len(d)==959 and d.subject.nunique()==183
    assert np.array_equal(d.up.to_numpy(),(d.pp_end>d.pp_start).to_numpy())
    assert not pd.concat([d[['case','start']].rename(columns={'start':'t'}),d[['case','end']].rename(columns={'end':'t'})]).duplicated().any()
    w=1/d.subject.map(d.subject.value_counts()).values
    return inputs_unrolled(d),torch.Tensor(d.up.values),torch.Tensor(w/w.mean())
class Center(Model):
    def __init__(self):super().__init__(True)
    def forward(self,x):return head(self,*features(self,x),True)
def make(kind):
    if kind=='center':return Center()
    from relative import build
    return build(kind)
def run(kind,seed,x,y,w):
    torch.manual_seed(seed)
    net=make(kind)
    nparams=sum(p.numel() for p in net.parameters())
    path=WEIGHTS/f'{kind}_{seed}.pt'
    if path.exists():
        raise RuntimeError('Checkpoint exists. Refusing to replace a completed run.')
    gen=torch.Generator().manual_seed(800+seed)
    aug=torch.Generator().manual_seed(1800+seed)
    opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.01)
    print(kind,seed,nparams,flush=True)
    t0=time.monotonic()
    logs=[]
    for ep in range(18):
        totals=np.zeros(4)
        for i in torch.randperm(len(y),generator=gen).split(64):
            pred=net(x[i])
            aux=net.contrastive(x[i],aug) if kind=='relative_nce' else pred.new_zeros(len(i))
            bce=F.binary_cross_entropy_with_logits(pred,y[i],reduction='none')
            loss=((bce+0.1*aux)*w[i]).mean()
            assert torch.isfinite(loss)
            opt.zero_grad()
            loss.backward()
            opt.step()
            totals+=[float(loss.detach())*len(i),float(bce.detach().sum()),float(aux.detach().sum()),float(((pred>0)==y[i]).sum())]
        row=dict(method=kind,seed=seed,epoch=ep+1,total=totals[0]/len(y),bce=totals[1]/len(y),aux=totals[2]/len(y),batch_acc=totals[3]/len(y),seconds=time.monotonic()-t0)
        logs.append(row)
        if ep in [0,4,9,17]:print(kind,seed,'epoch',ep+1,np.round(totals/len(y),4),round(row['seconds'],2),'s',flush=True)
        pd.DataFrame(logs).to_csv(WEIGHTS/f'{kind}_{seed}.csv',index=False)
    assert all(torch.isfinite(p).all() for p in net.parameters())
    torch.save(net.state_dict(),path)
if __name__=='__main__':
    x,y,w=vital()
    print('Source',x.shape,'threads',torch.get_num_threads(),'logical cores',os.cpu_count(),flush=True)
    for kind in sys.argv[1:]:
        for seed in SEEDS:run(kind,seed,x,y,w)
