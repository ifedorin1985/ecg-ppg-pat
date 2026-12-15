"""Separate diagnostic. Begin at first 10 s with two finite nonflat traces."""
from minute import *
def active(x):
    return np.isfinite(x).all() and np.all(np.ptp(x,axis=1)>0)
def align(x):
    for a in range(0,x.shape[1]-4999,5000):
        if active(x[:,a:a+5000]):
            out=blank()
            u=x[:,a:a+30000]
            out[:,:u.shape[1]]=u
            return a/500,out
    return np.nan,blank()

def bcn_live(path):
    import vitaldb
    names=['ECG_WAV','PLETH']
    vf=vitaldb.VitalFile(str(path),track_names=names)
    def cut(n):
        out=np.empty((2,n),float)
        for j,name in enumerate(names):
            t=vf.trks[name]
            z=fx['assemble'](t,n)[0]
            step=int(500/t.srate)
            tail=np.flatnonzero(np.isfinite(z[-step:]))
            if len(tail):
                last=len(z)-step+tail[-1]
                z[last+1:]=z[last]
            out[j]=z
        return out
    # Truncate before interpolation at the timer and at the end of each candidate block.
    if active(cut(5000)):return 0,cut(30000)
    span=cut(7200*500)
    for a in range(0,7200,10):
        if not active(span[:,a*500:(a+10)*500-4]):continue
        z=cut((a+10)*500)[:,-5000:]
        if active(z):
            return a,cut((a+60)*500)[:,-30000:]
    return np.nan,blank()
def vital_live(case,sid):
    if (root/'seq_vital'/f'{case}_p.npy').exists():
        x=[np.load(root/'seq_vital'/f'{case}_{k}.npy',mmap_mode='r') for k in 'ep']
    else:
        with np.load(root/'vital_arrays'/f'{case}_{int(sid)}.npz') as f:x=[f[k] for k in 'ep']
    return align(np.stack(x))
def uq_live(case):
    length=720000
    raw=np.full((length,2),np.nan,dtype=np.float32)
    with ZipFile(root/'queensland'/f'case{case:02}_first2h.zip') as z:
        files=sorted(n for n in z.namelist() if re.search(r'fulldata_\d+\.csv$',n,re.I))
        for name in files[:12]:
            with z.open(name) as f:
                cols=['RelativeTimeMilliseconds','ECG','Pleth']
                g=pd.read_csv(f,usecols=cols,encoding='latin1',index_col=False)[cols].apply(pd.to_numeric,errors='coerce')
            idx=g.iloc[:,0].to_numpy().astype(int)//10
            ok=(idx>=0)&(idx<length)
            raw[idx[ok]]=g.iloc[ok,1:].to_numpy()
    for a in range(0,length-999,1000):
        if active(raw[a:a+1000].T):
            y=raw[a:a+6000]
            out=blank()
            out[:,:len(y)*5]=np.stack([np.interp(np.arange(len(y)*5)/5,np.arange(len(y)),x).astype('f') for x in y.T])
            return a/100,out
    return np.nan,blank()
def mimic_live(case):
    import wfdb
    physical=r.funcs(r.A/'mimic_original_fetch.py',['physical_channels'],dict(np=np,wfdb=wfdb))['physical_channels']
    rid=f'{case:03d}'
    folder=root/'mimic_original'/rid
    main=wfdb.rdheader(str(folder/rid))
    nframes=min(int(7200*main.fs),main.sig_len)
    tracks=[]
    pos=0
    for name,length in zip(main.seg_name,main.seg_len):
        if pos>=nframes:break
        n=min(length,nframes-pos)
        if n<=0:continue
        if name!='~':
            base=folder/name
            h=wfdb.rdheader(str(base))
            names=[x.upper() for x in h.sig_name]
            idx=[next((names.index(k) for k in choices if k in names),None) for choices in
                 [('II','I','V','III','MCL1','AVF','ECG'),('PLETH','PLE','PLET')]]
            if None not in idx:
                assert h.fs==main.fs
                tracks.append((pos,pos+n,list(physical(base,h,idx))))
        pos+=n
    def cut(a,duration):
        out=blank()[:,:duration*500]
        for start,end,signals in tracks:
            left=max(start,int(a*main.fs));right=min(end,int((a+duration)*main.fs))
            if left>=right:continue
            l,h=[round(z*500/main.fs)-a*500 for z in (left,right)]
            for j,(signal,spf) in enumerate(signals):
                x=signal[(left-start)*spf:(right-start)*spf]
                out[j,l:h]=np.interp(np.arange(h-l)*main.fs*spf/500,np.arange(len(x)),x).astype('f')
        return out
    for a in range(0,7200,10):
        if active(cut(a,10)):return a,cut(a,60)
    return np.nan,blank()
def mover_live(rows):
    start=min(z['start'] for z in rows if 'raw' in z)
    end=start
    anchor=None
    out=blank()
    for z in sorted([z for z in rows if z.get('start',-np.inf)>=start],key=lambda q:q['start']):
        if z['start']>=start+7200 or z['start']>end+120:break
        if anchor is not None and z['start']>=anchor+60:break
        end=max(end,z['end']+1)
        if 'raw' not in z:continue
        with np.load(r.M/'decoded'/z['raw']) as dy:
            dt,h=dy['dt'],dy['h']
            batch=dy['y'][:,:4]
            first=np.r_[0,np.cumsum(h)[:-1]]
            for j in range(0,len(h)-9,10):
                stamps=dt[j:j+10]
                if anchor is not None and stamps[0]>anchor+50:break
                if not (h[j:j+10]==100).all() or np.max(np.abs(stamps-stamps[0]-np.arange(10)))>1.05 or np.max(abs(np.diff(stamps)-1))>1.05:continue
                y=batch[first[j]:first[j]+1000]
                if y.min()==-32768 or y.max()==32767:continue
                piece=np.stack([np.interp(np.arange(5000)*(len(v)/5000),np.arange(len(v)),v) for v in (y[:,:3].reshape(-1),y[:,3])])
                if anchor is None:
                    if not active(piece):continue
                    anchor=stamps[0]
                if stamps.min()<anchor or stamps.max()>=anchor+60:continue
                ix=int(np.rint((stamps[0]-anchor)/10))
                if ix>=6 or np.isfinite(out[:,ix*5000:(ix+1)*5000]).any():continue
                out[:,ix*5000:(ix+1)*5000]=piece
    return (anchor-start if anchor is not None else np.nan),out

def live(src,d):
    cols=['dataset','subject']+(['case'] if src in ['mq','vital'] else [])
    keys=d[cols].drop_duplicates()
    if src=='bcn':files=pd.read_csv(r.B/'selection.csv').set_index('session_id')['filename']
    if src=='mover':units=mover_index()
    rows=[]
    for i,row in enumerate(keys.itertuples(),1):
        if src=='bcn':a,x=bcn_live(r.B/'bcn'/files.at[row.subject])
        elif src=='mover':a,x=mover_live(units[row.subject][1])
        elif src=='vital':a,x=vital_live(row.case,row.subject)
        elif row.dataset=='MIMIC':a,x=mimic_live(row.case)
        elif row.dataset=='Queensland':a,x=uq_live(row.case)
        if np.isfinite(a):assert active(x[:,:5000])
        rows.append((a,*estimate(x)))
        if i%30==0:print(src,i,flush=True)
    keys=keys.copy()
    keys[['anchor','complete','valid','center']]=np.array(rows)
    return d[cols].merge(keys,on=cols,validate='many_to_one',how='left')
def run_live(src):
    d=r.keys(src)
    cc=live(src,d)
    with np.load(T/f'{src}_minute.npz') as z:
        centers=z['center']
        values=z['values']
    now=cc.anchor.to_numpy()==0
    np.testing.assert_array_equal(cc.center.values[now],centers[now])
    print(src,'live calibration verified',flush=True)
    changed=~now & cc.center.notna().to_numpy() & (cc.center.to_numpy()!=centers)
    values[~cc.center.notna().to_numpy(),:,2]=np.nan
    if changed.any():
        e,p=r.recover(src,d)
        for i in np.flatnonzero(changed):
            c=cc.center.iloc[i]
            for w in range(2):
                z=r.sosfiltfilt(r.E,e[i,w].astype(float))
                v=r.pat['slopes'](p[i,w])
                dv=np.gradient(v)
                thr=.45*np.quantile(dv,.975)
                rh=r.pat['beats'](z)
                values[i,w,2]=r.pat['locate'](rh,dv,thr,int(c)//2,v)
    np.savez(T/f'{src}_live.npz',anchor=cc.anchor.to_numpy(),valid=cc.valid.to_numpy(),center=cc.center.to_numpy(),delay=values[:,1,2]-values[:,0,2])
    print(src,'live saved',flush=True)
if __name__=='__main__':run_live(sys.argv[1])
