"""Original 10-second screen on MOVER. No pairing or prediction during offset inspection."""
from decode import *
sys.path.insert(0,str(Path("analysis/outputs").resolve()))
from direction_features import P,E,F,sosfiltfilt,find_peaks,optical
from art_triplets import window
from scipy.signal import resample_poly
W=O/'windows'
W.mkdir(exist_ok=True)
def beats64(v):
    peaks=find_peaks(v,distance=150,prominence=.22)[0]
    return np.asarray([np.interp(np.linspace(i,j,64),np.arange(i,j+1),v[i:j+1]) for i,j in zip(peaks,peaks[1:]) if 165<=j-i<=775])
def samples(y):
    n=len(y)
    return [np.interp(np.arange(5000)*(len(v)/5000),np.arange(len(v)),v) for v in (y[:,:3].reshape(-1),y[:,3],y[:,4]*.01)]
def delays(e,v,a):
    z=sosfiltfilt(E,e.astype(float))
    sign=1 if np.quantile(z,.99)>-np.quantile(z,.01) else -1
    r=find_peaks(sign*z,distance=150,prominence=max(.05,np.quantile(sign*z,.98)*.45))[0]
    if len(r)<9 or len(r)>24:return
    rr=np.diff(r)/500
    if min(rr)<.33 or max(rr)>1.55 or np.std(rr)/np.mean(rr)>.13:return
    v=np.gradient(v)
    lag,art=[],[]
    for i,j in zip(r,r[1:]):
        k=int(np.argmax(v[i:j])); l=int(np.argmax(a[i:j]))
        if 2<k<j-i-3 and v[i+k]>.001:lag.append(2*k)
        if 2<l<j-i-3:art.append(2*l)
    if len(lag)>=6:
        mad=np.median(abs(lag-np.median(lag)))
        if mad<=20:return np.median(lag),np.median(art) if len(art)>0 else np.nan
def process(file):
    with np.load(file) as cache:dt,h,y=[cache[k] for k in ('dt','h','y')]
    times=[];idx=[];hr=[];pp=[];amp=[];z=[];lag=[];al=[];q=Counter()
    for j in range(0,len(h)-9,10):
        q['total']+=1
        stamps=dt[j:j+10]
        if not (h[j:j+10]==100).all() or np.max(np.abs(stamps-stamps[0]-np.arange(10)))>1.05 or np.max(abs(np.diff(stamps)-1))>1.05: continue
        k=h[:j].sum()
        raw=y[k:k+1000]
        if raw.min()==-32768 or raw.max()==32767:continue
        q['contiguous']+=1
        e,p,a=samples(raw)
        o=optical(p)
        if o is None:continue
        d=delays(e,o[1],a)
        if d is not None:lag.append(d[0]);al.append(d[1])
        win=window(e,p,a,0)
        if win is None:continue
        q['window']+=1
        beats=beats64(o[1])
        if len(beats)<6:continue
        half=len(beats)//2
        parts=np.stack([np.median(b,axis=0) for b in (beats,beats[:half],beats[half:])])
        zz=parts-parts.mean(1,keepdims=True)
        norms=np.linalg.norm(zz,axis=1,keepdims=True)
        if norms.min()<1e-7:continue
        zz/=norms
        if zz[1]@zz[2]<.98:continue
        times.append(stamps[0]);idx.append(k);hr.append(win['hr']);pp.append(win['pp']);amp.append(win['amp']);z.append(zz)
    dest=W/file.name
    temp=dest.with_suffix('.partial.npz')
    np.savez(temp,t=times,idx=idx,hr=hr,pp=pp,amp=amp,z=z,delay=lag,art=al,audit=[q[key] for key in ('total','contiguous','window')])
    temp.replace(dest)
def work(worker,nworker,live):
    while True:
        ls=sorted([f for f in DIR.glob('*.npz') if int(f.stem.split('_')[1])%nworker==worker and not (W/f.name).exists()])
        for f in ls:
            try:process(f)
            except (OSError,EOFError,ValueError) as err:
                print(f.name,type(err).__name__,str(err)[:120],flush=True)
                time.sleep(1)
                process(f)
        if not live or (not ls and all((O/f'{s}.complete').exists() and (O/f'{s}.complete').read_text()==str(2**31) for s in ['e1','e2','e3','sis'])):break
        time.sleep(3)
if __name__=='__main__':work(int(sys.argv[1]),int(sys.argv[2]),'live' in sys.argv)

