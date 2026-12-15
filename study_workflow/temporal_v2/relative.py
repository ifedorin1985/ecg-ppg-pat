"""Compare complete ECG--PPG lag profiles in the frequency domain."""
import torch
from torch.nn import functional as F
from relation_train import Model
from frozen import features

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
