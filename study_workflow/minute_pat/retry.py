"""Secondary analysis. Cross-correlation for the search centre, never the label."""
from minute import *
def profile(x):
    cc=[]
    for e,p in x.reshape(2,6,5000).transpose(1,0,2):
        if not (np.isfinite(e).all() and np.isfinite(p).all()):continue
        if min(np.ptp(e),np.ptp(p))==0:continue
        a,b=r.normalized(e[None,None],p[None,None])[0,0].astype(float)
        a=np.abs(a)
        b=np.maximum(0,np.diff(b,prepend=b[0]))
        a-=a.mean()
        b-=b.mean()
        la,lb=np.linalg.norm(a),np.linalg.norm(b)
        if min(la,lb)<1e-8:continue
        # Full 10 s norm. No wrap between edges of a block.
        cc.append(np.correlate(b/lb,a/la,'full')[999:1099])
    if not cc:return np.nan
    return 10*np.argmax(np.median(cc,axis=0))
def fit(src,d):
    a=pd.read_csv(T/f'{src}_cal.csv')
    cols=['dataset','subject']+(['case'] if src in ['mq','vital'] else [])
    assert len(a)==len(d[cols].drop_duplicates())
    if src=='bcn':files=pd.read_csv(r.B/'selection.csv').set_index('session_id')['filename']
    if src=='mover':units=mover_index()
    for row in a[a.valid==0].itertuples():
        if src=='bcn':sample=bcn_minute(r.B/'bcn'/files.at[row.subject])
        elif src=='mover':sample=mover_minute(units[row.subject][1])
        elif src=='vital':sample=vital_minute(row.case,row.subject)
        elif row.dataset=='MIMIC':sample=mimic_minute(row.case)
        elif row.dataset=='Queensland':sample=uq_minute(row.case)
        assert estimate(sample)[1]==0
        a.at[row.Index,'center']=profile(sample)
    return d[cols].merge(a,on=cols,validate='many_to_one',how='left')
def run2(src):
    d=r.keys(src)
    with np.load(T/f'{src}_minute.npz') as z:
        centers=z['center']
        values=z['values']
    cc=fit(src,d)
    ok=np.isfinite(centers)
    np.testing.assert_array_equal(cc.center.values[ok],centers[ok])
    print(src,'centres fixed',flush=True)
    e,p=r.recover(src,d)
    for i in np.flatnonzero(~ok):
        c=cc.center.iloc[i]
        if not np.isfinite(c):continue
        for w in range(2):
            z=r.sosfiltfilt(r.E,e[i,w].astype(float))
            v=r.pat['slopes'](p[i,w])
            dv=np.gradient(v)
            thr=.45*np.quantile(dv,.975)
            rh=r.pat['beats'](z)
            values[i,w,2]=r.pat['locate'](rh,dv,thr,int(c)//2,v)
    np.savez(T/f'{src}_retry.npz',center=cc.center.to_numpy(),delay=values[:,1,2]-values[:,0,2])
    print(src,'retry done',flush=True)
if __name__=='__main__':run2(sys.argv[1])

