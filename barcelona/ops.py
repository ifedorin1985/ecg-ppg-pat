"""Original network classes, lag operators and paired crop scoring functions."""
from pathlib import Path
import torch,hashlib,json
from torch import nn
from torch.nn import functional as F
D=Path(__file__).resolve().parent
LAGS=[0,-5,5,-10,10,-20,20,-40,40]
SEEDS=[71,117,208]
torch.use_deterministic_algorithms(True)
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
def direction(r):
    local=torch.cat([r[:,:,-20:],r[:,:,:21]],-1)
    # average all maximizing lags to preserve antisymmetry on ties
    maxima=(local==local.amax(-1,keepdim=True)).float()
    return -((maxima*torch.arange(-20,21)).sum(-1)/maxima.sum(-1)).flatten()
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

def load(kind,seed):
    net=Model(False) if kind=='fusion' else build(kind)
    f=D/'weights'/f'{kind}_{seed}.pt'
    digest=hashlib.sha256(f.read_bytes()).hexdigest()
    assert digest==json.loads((D/'weights.json').read_text())['weights/'+f.name]
    net.load_state_dict(torch.load(f,map_location='cpu',weights_only=True))
    return net.eval().requires_grad_(False),digest
