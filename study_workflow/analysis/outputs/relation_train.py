from relation_data import R,data,OUT,np,pd
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(3)
SEEDS=[71,117,208]
def inputs(d):
    x=np.empty((len(d),2,2,1000),np.float32)
    for (s,c),g in d.groupby(['dataset','case']):
        with np.load(R/f'{s}_{c}.npz') as r:
            t=g[['start','end']].values
            idx=np.searchsorted(r['t'],t)
            assert np.array_equal(r['t'][idx],t)
            x[g.index]=r['x'][idx]
    x=torch.tensor(x)
    # Apply the same coarse monitor offset as the previous PAT baseline, no individual alignment.
    for s,k in [('VitalDB',71),('MIMIC',29),('Queensland',53)]:
        ix=np.flatnonzero(d.dataset==s)
        x[ix,:,0]=x[ix,:,0].roll(k,-1)
    return x
class Model(nn.Module):
    def __init__(self,rel):
        super().__init__()
        self.rel=rel
        self.enc=nn.Sequential(nn.Conv1d(4,12,9,padding=4,padding_mode='circular',groups=2),
            nn.GELU(),nn.Conv1d(12,8,7,padding=3,padding_mode='circular',groups=2),nn.GELU())
        self.head=nn.Linear(16,1,bias=False)
        if rel:
            self.lag=nn.Sequential(nn.Linear(4*41,16),nn.Tanh(),nn.Linear(16,1,bias=False))
    def forward(self,x):
        n=len(x)
        e,p=x.flatten(0,1).unbind(1)
        z=self.enc(torch.stack([e,e.abs(),p,5*(p-p.roll(1,-1))],1))
        m=z.mean(-1)
        sd=z.std(-1,unbiased=False)
        pooled=torch.cat([m,sd],1).reshape(n,2,-1)
        base=self.head((pooled[:,1]-pooled[:,0])*10).flatten()
        if not self.rel:return base
        a,b=((z-m[...,None])/(sd[...,None]+1e-5)).chunk(2,1)
        cc=torch.fft.irfft(torch.fft.rfft(a).conj()*torch.fft.rfft(b),n=1000)/1000
        cc=torch.cat([cc[:,:,-20:],cc[:,:,:21]],2)
        q=F.softmax(12*cc,dim=2).reshape(n,2,-1)
        v=(q[:,1]-q[:,0])*5
        return base+(self.lag(v)-self.lag(-v)).flatten()/2
def train(x,y,w,kind,seed):
    torch.manual_seed(seed)
    net=Model(kind=='relation')
    opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.01)
    gen=torch.Generator().manual_seed(800+seed)
    for ep in range(18):
        for i in torch.randperm(len(y),generator=gen).split(64):
            pred=net(x[i])
            loss=F.binary_cross_entropy_with_logits(pred,y[i],weight=w[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if ep in (0,17):print(kind,seed,ep,float(loss.detach()),flush=True)
    return net.eval()
@torch.inference_mode()
def predict(net,x):
    return torch.cat([net(a) for a in x.split(96)]).numpy()
def run():
    d=data()
    x=inputs(d)
    ix=d.dataset.eq('VitalDB').values
    test=d[~ix].copy().reset_index(drop=True)
    y=torch.Tensor(d.up.values[ix])
    w=1/d.loc[ix,'subject'].map(d.loc[ix,'subject'].value_counts()).values
    w=torch.Tensor(w/w.mean())
    assert ix.sum()==959 and len(test)==1032
    tr,te=x[ix],x[~ix]
    for kind in ['fusion','relation']:
        for seed in SEEDS:
            name=R/f'{kind}_{seed}.pt'
            if name.exists():
                net=Model(kind=='relation')
                net.load_state_dict(torch.load(name,weights_only=True))
                net.eval()
            else:
                net=train(tr,y,w,kind,seed)
                torch.save(net.state_dict(),name)
            test[f'{kind}_{seed}']=predict(net,te)
            for k in [2,5,10]:
                for a,b in [(k,k),(-k,-k),(k,-k),(-k,k)]:
                    shifted=te.clone()
                    for j,offset in enumerate([a,b]):shifted[:,j,0]=te[:,j,0].roll(offset,-1)
                    scores=predict(net,shifted)
                    if kind=='fusion':
                        assert np.max(np.abs(scores-test[f'{kind}_{seed}'].values))<1e-4
                    else:test[f's{a}_{b}_{seed}']=scores
            test.to_csv(OUT/'relation_logits.csv',index=False)
if __name__=='__main__':run()
