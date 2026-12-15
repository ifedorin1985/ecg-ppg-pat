import numpy as np
from scipy.signal import butter,sosfiltfilt,find_peaks
bp=lambda lo,hi:butter(3,[lo,hi],fs=500,btype='bandpass',output='sos')
P,E,F=bp(.5,8),bp(5,25),bp(.7,40)
def mad(x):return np.median(abs(x-np.median(x)))

def optical(raw):
    if not np.isfinite(raw).all():return
    x=sosfiltfilt(P,raw.astype(float))
    lo,hi=np.quantile(x,[.05,.95])
    if hi-lo<.1:return
    v=(x-np.median(x))/(hi-lo)
    peaks=find_peaks(v,distance=150,prominence=.22)[0]
    ij=[(i,j) for i,j in zip(peaks,peaks[1:]) if 165<=j-i<=775]
    if len(ij)<6:return
    beats=np.array([np.interp(np.linspace(i,j,64),np.arange(i,j+1),v[i:j+1]) for i,j in ij])
    rr=np.array([j-i for i,j in ij])
    med=np.median(beats,0)
    z=med-med.mean()
    z/=max(np.linalg.norm(z),1e-8)
    return np.r_[np.log(hi-lo),30000/np.median(rr),mad(rr),mad(np.ptp(beats,axis=1)),np.median(abs(beats-med)),z[::3]],v
def estimate(raw,v,center):
    z=sosfiltfilt(E,raw.astype(float))
    sign=1 if np.quantile(z,.99)>-np.quantile(z,.01) else -1
    r=find_peaks(sign*z,distance=150,prominence=max(.05,np.quantile(sign*z,.98)*.45))[0]
    half=int(min(100,.42*np.median(np.diff(r))))
    dv=np.gradient(v)
    threshold=.45*np.quantile(dv,.975)
    vals=[]
    for i in r:
        l=i+center-half;b=i+center+half
        if l<0 or b>len(v):continue
        k=l+np.argmax(dv[l:b])
        if k<=l+2 or k>=b-3 or dv[k]<threshold or k<80:continue
        base=v[k-80:k].min()
        foot=k-(v[k]-base)/dv[k]
        vals.append([2*(k-i),2*(foot-i)])
    if len(vals)<6:return [np.nan]*4
    return [*np.median(vals,0),*np.median(abs(vals-np.median(vals,0)),0)]
def window(e,p,a,t):
    sl=slice(t*500,(t+10)*500)
    e,p,a=(np.asarray(x[sl],dtype=float) for x in (e,p,a))
    if not all(np.isfinite(x).all() for x in (e,p,a)): return
    if a.min()<25 or a.max()>250 or np.max(abs(np.diff(a)))>15: return
    z=sosfiltfilt(butter(3,[5,25],fs=500,btype='bandpass',output='sos'),e)
    sign=1 if np.quantile(z,.99)>-np.quantile(z,.01) else -1
    r=find_peaks(sign*z,distance=150,prominence=max(.05,np.quantile(sign*z,.98)*.45))[0]
    if len(r)<9 or len(r)>24:return
    rr=np.diff(r)/500
    if min(rr)<.33 or max(rr)>1.55 or np.std(rr)/np.mean(rr)>.13:return
    # Check arterial pulse morphology and one-to-one relation to electrical beats.
    peaks=find_peaks(a,distance=int(.65*np.median(rr)*500),prominence=8)[0]
    vals=[]; delays=[]
    for l,h in zip(r[:-1],r[1:]):
        peak=peaks[(peaks>=l+30)&(peaks<=min(h-1,l+240))]
        if len(peak)!=1: return
        peak=int(peak[0])
        base=np.min(a[l:peak])
        pp=a[peak]-base
        if not (35<=base<=150 and 60<=a[peak]<=240 and 10<=pp<=120):return
        vals.append(pp);delays.append((peak-l)/500)
    if np.std(delays)>.06:return
    vals=np.array(vals)
    if np.quantile(vals,.9)-np.quantile(vals,.1)>12:return
    half=len(vals)//2
    pp=np.array([np.median(g) for g in (vals,vals[::2],vals[1::2],vals[:half],vals[half:])])
    optical=sosfiltfilt(butter(3,[.5,8],fs=500,btype='bandpass',output='sos'),p)
    amp=np.quantile(optical,.95)-np.quantile(optical,.05)
    if amp<.1:return
    return dict(t=t,hr=60/np.median(rr),pp=pp,amp=amp)
def match(i,j,order):
    used=set()
    for k in order:
        if i[k] in used or j[k] in used:continue
        used.update([i[k],j[k]])
        yield k
