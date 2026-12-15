"""Standalone PyTorch inference on prefiltered and normalized paired signals. See README."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F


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

def features(net,x):
    n=len(x)
    e,p=x.flatten(0,1).unbind(1)
    z=net.enc(torch.stack([e,e.abs(),p,5*(p-p.roll(1,-1))],1))
    m=z.mean(-1);sd=z.std(-1,unbiased=False)
    pool=torch.cat([m,sd],1).reshape(n,2,-1)
    base=net.head((pool[:,1]-pool[:,0])*10).flatten()
    a,b=((z-m[...,None])/(sd[...,None]+1e-5)).chunk(2,1)
    cc=torch.fft.irfft(torch.fft.rfft(a).conj()*torch.fft.rfft(b),n=1000)/1000
    return base,cc.reshape(n,2,4,1000)

def head(net,base,cc,anchor):
    # Full-circle joint energy, identical for A,B and symmetric under swapping them.
    # A common roll rotates the energy. Gather the SAME 41 positions in each window.
    origin=cc.square().sum((1,2)).argmax(-1) if anchor else torch.zeros(len(cc),dtype=torch.long)
    ix=(origin[:,None]+torch.arange(-20,21))%1000
    local=cc.gather(3,ix[:,None,None,:].expand(-1,2,4,-1))
    q=F.softmax(12*local,dim=-1).reshape(len(cc),2,-1)
    v=(q[:,1]-q[:,0])*5
    return base+(net.lag(v)-net.lag(-v)).flatten()/2

class Center(Model):
    def __init__(self):super().__init__(True)
    def forward(self,x):return head(self,*features(self,x),True)

def relative_lags(cc):
    # cc: B x 2 x 4 x L. A common circular translation multiplies both
    # spectra by the same phase, which cancels in the conjugate product.
    length=cc.shape[-1]
    f=torch.fft.rfft(F.normalize(cc-cc.mean(-1,keepdim=True),dim=-1,eps=1e-6))
    return torch.fft.irfft(f[:,0].conj()*f[:,1],n=length)

def relative_head(net,base,r):
    # Swapping windows reflects r in 0. The head is odd, including ties.
    local=torch.cat((r[:,:,-20:],r[:,:,:21]),dim=-1)
    q=F.softmax(12*local,dim=-1)
    v=((q-q.flip(-1))*5).flatten(1)
    return base+(net.lag(v)-net.lag(-v)).flatten()/2

class Relative(Model):
    def __init__(self):super().__init__(True)
    def forward(self,x):
        base,cc=features(self,x)
        return relative_head(self,base,relative_lags(cc))
    def contrastive(self,x,generator=None):
        # Two disjoint 5 s views of each window. A positive preserves the observed
        # change in timing up to within-window variation. Hard negatives translate
        # only the second view's relative profile by +/-40,80,120 ms.
        n=len(x)
        views=torch.cat((x[...,:500],x[...,500:]),0)
        e,p=views.flatten(0,1).unbind(1)
        z=self.enc(torch.stack([e,e.abs(),p,5*(p-p.roll(1,-1))],1))
        z=(z-z.mean(-1,keepdim=True))/(z.std(-1,unbiased=False,keepdim=True)+1e-5)
        a,b=z.chunk(2,1)
        cc=torch.fft.irfft(torch.fft.rfft(a).conj()*torch.fft.rfft(b),n=500)/500
        r=relative_lags(cc.reshape(n*2,2,4,500))
        u,v=F.normalize(r.flatten(1),dim=1).reshape_as(r).chunk(2,dim=0)
        logits=torch.stack([(u*v.roll(k,-1)).sum((1,2)) for k in [0,-4,4,-8,8,-12,12]],dim=1)/.1
        return -F.log_softmax(logits,dim=1)[:,0]

class Augmented(Model):
    """Ordinary fixed-crop lag model with a random shared shift, trained in VitalDB's frame."""
    def __init__(self):
        super().__init__(True)
        self.g=torch.Generator().manual_seed(1800+torch.initial_seed())
    def forward(self,x):
        if self.training:
            k=torch.randint(-20,21,(len(x),),generator=self.g)+71
            idx=(torch.arange(1000)[None,:]-k[:,None])%1000
            x=x.clone()
            x[:,:,0]=x[:,:,0].gather(2,idx[:,None].expand(-1,2,-1))
        return super().forward(x)

def build(kind):
    if kind in ('relative','relative_nce'):return Relative()
    if kind=='aug':return Augmented()
    raise ValueError(kind)
    
def load_ensemble(kind, folder=None):
    """Each ensemble averages three final checkpoints."""
    base=Path(folder) if folder else Path(__file__).resolve().parent/'weights'
    nets=[]
    for seed in (71,117,208):
        model=Center() if kind=='center' else build(kind)
        saved=torch.load(base/f'{kind}_{seed}.pt',map_location='cpu',weights_only=True)
        model.load_state_dict(saved)
        nets.append(model.eval().requires_grad_(False))
    return nets

@torch.inference_mode()
def logits(nets,x,offset=0):
    """x is float32 [batch, window A/B, ECG/PPG, time 1000]. Positive means B has higher PP."""
    if x.ndim!=4 or x.shape[1:]!=(2,2,1000) or x.dtype!=torch.float32 or not torch.isfinite(x).all():
        raise ValueError("Expected finite float32 [N,2,2,1000] at 100 Hz")
    if offset:
        x=x.clone()
        x[:,:,0]=x[:,:,0].roll(int(offset),-1)
    return torch.stack([net(x) for net in nets]).mean(0)
