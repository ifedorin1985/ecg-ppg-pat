"""Untrained control added before inspecting v2 external accuracy. ECG magnitude and positive optical slope."""
from core import *
from external import external
from relative import relative_lags
from evaluate import LOCAL
def profiles(x):
    e,p=x.unbind(2)
    z=torch.stack([e.abs(),(p-p.roll(1,-1)).clamp(min=0)],dim=2)
    a,b=F.normalize(z-z.mean(-1,keepdim=True),dim=-1).unbind(2)
    return relative_lags(torch.fft.irfft(torch.fft.rfft(a).conj()*torch.fft.rfft(b),n=1000).unsqueeze(2))
def direction(r):
    local=torch.cat([r[:,:,-20:],r[:,:,:21]],-1)
    # average all maximizing lags to preserve antisymmetry on ties
    maxima=(local==local.amax(-1,keepdim=True)).float()
    return -((maxima*torch.arange(-20,21)).sum(-1)/maxima.sum(-1)).flatten()
def run():
    d,x=external()
    r=profiles(x)
    def roll(a,b):return direction(r.roll(a-b,-1))
    scores={'plain':roll(0,0),'no_offset':roll(0,0)}
    for k in [2,5,10]:
        for a,b in [(k,k),(-k,-k),(k,-k),(-k,k)]:
            scores[f's{a}_{b}']=roll(a,b)
    assert torch.equal(direction(profiles(move(x[::9],5,-5))),roll(5,-5)[::9])
    assert torch.equal(direction(profiles(x[::9].flip(1))),-roll(0,0)[::9])
    np.savez(LOCAL/'analytic.npz',**{k:v.numpy() for k,v in scores.items()})
if __name__=='__main__':run()
