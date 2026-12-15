from collision_data import read,OUT,CACHE,np,pd,ProcessPoolExecutor
from scipy.signal import butter,sosfiltfilt,find_peaks
D=CACHE/'direction'
def cohort():
    g=pd.read_csv(OUT/'collision_pairs.csv')
    g=g[(g.group=='near')&g.change&((g.dataset=='VitalDB')|(g.minutes==120))].reset_index(drop=True)
    assert len(g)==1992
    return g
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
def cardiac(raw,v):
    z=sosfiltfilt(E,raw.astype(float))
    sign=1 if np.quantile(z,.99)>-np.quantile(z,.01) else -1
    r=find_peaks(sign*z,distance=150,prominence=max(.05,np.quantile(sign*z,.98)*.45))[0]
    rr=np.diff(r)
    ec=sign*sosfiltfilt(F,raw.astype(float))
    beats=np.stack([ec[i-40:i+160] for i in r if i>=40 and i+160<=5000])
    template=np.median(beats,0)
    scale=max(np.ptp(template),1e-7)
    features=np.r_[30000/np.median(rr),mad(rr),np.log(scale),np.median(abs(beats-template))/scale,template[::8]/scale]
    dv=np.gradient(v)
    delays=[]
    for i,j in zip(r,r[1:]):
        b=min(i+251,j)
        k=np.argmax(dv[i+30:b])+i+30
        if k>i+31 and k<b-2 and dv[k]>.001:delays.append(2*(k-i))
    d=np.array(delays)
    if len(d)<6:return features,np.nan,np.nan
    return features,np.median(d),mad(d)
def process(job):
    src,case,sid,times=job
    path=D/f'{src}_{case}.npz'
    if path.exists():return
    e,p,_=read(src,case,sid)
    hist={}
    for t in sorted({i for s in times for i in range(max(0,s-290),s+1,10)}):
        w=optical(p[t*500:(t+10)*500])
        if w is None:continue
        hist[t]=w[0]
        if t in times:
            ec,pat,spread=cardiac(e[t*500:(t+10)*500],w[1])
            hist[(t,'ec')]=np.r_[ec,pat,spread]
    fields=[]
    for t in times:
        x=hist[t]
        row=[x,hist[t,'ec']]
        for n in (6,30):
            v=[hist.get(i) for i in range(t-(n-1)*10,t+1,10)]
            if any(a is None for a in v):row.append(np.full(2*len(x),np.nan))
            else:row.append(np.r_[np.median(v,0),np.median(v[-n//2:],0)-np.median(v[:n//2],0)])
        fields.append(row)
    np.savez(path,t=times,**{k:np.stack(a) for k,a in zip(['ppg','ecg','m1','m5'],zip(*fields))})
if __name__=='__main__':
    D.mkdir(exist_ok=True)
    jobs=[(s,c,sid,sorted(set(g.start)|set(g.end))) for (s,c,sid),g in cohort().groupby(['dataset','case','subject'])]
    with ProcessPoolExecutor(5) as pool:
        for i,_ in enumerate(pool.map(process,jobs),1):
            if i%40==0:print(i,flush=True)

