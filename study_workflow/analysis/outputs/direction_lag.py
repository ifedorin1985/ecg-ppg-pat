from direction_features import *
Z=D/'lag'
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
def calc(job):
    src,c,sid,times=job
    path=Z/f'{src}_{c}.npz'
    if path.exists():return
    e,p,_=read(src,c,sid)
    center={'VitalDB':355,'Queensland':265,'MIMIC':145}[src]
    l=[]
    for t in times:
        sl=slice(t*500,(t+10)*500)
        l.append(estimate(e[sl],optical(p[sl])[1],center))
    np.savez(path,t=times,lag=l)
if __name__=='__main__':
    Z.mkdir(exist_ok=True)
    jobs=[(s,c,sid,sorted(set(g.start)|set(g.end))) for (s,c,sid),g in cohort().groupby(['dataset','case','subject'])]
    with ProcessPoolExecutor(5) as pool:
        for i,_ in enumerate(pool.map(calc,jobs),1):
            if i%50==0:print(i,flush=True)
