"""Replay PAT and build PPG features on the archived matched pairs."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/'minute_pat'), str(ROOT/'joint_audit')]
from scores import read, score
from live_summary import data_live
from minute import r, T

SOURCES = ('bcn', 'mq', 'mover', 'vital')
WINDOW = 5000

def optical_features(p):
    v = r.sosfiltfilt(r.L, p.astype(float))
    lo, hi = np.quantile(v, [.05, .95])
    if hi <= lo:
        return np.full(18, np.nan)
    v = (v-np.median(v))/(hi-lo)
    peaks = r.find_peaks(v, distance=150, prominence=.22)[0]
    lengths = np.diff(peaks)
    good = (lengths >= 165) & (lengths <= 775)
    if good.sum() < 4:
        return np.full(18, np.nan)
    beats = np.array([np.interp(np.linspace(a,b,64),np.arange(a,b+1),v[a:b+1])
                      for a,b in zip(peaks[:-1][good],peaks[1:][good])])
    shape = np.median(beats, axis=0)
    return np.r_[np.log(hi-lo), 30000/np.median(lengths[good]),
                 (shape-shape.mean())[::4]]

def landmarks(rh, dv, threshold, center, v):
    empty = (np.nan,)*6
    if rh is None or not np.isfinite(center):
        return empty
    peaks, half = rh
    c = int(center)//2
    picked = []
    for i,j in zip(peaks,range(len(peaks))):
        a,b=i+c-half,i+c+half
        if a<0 or b>len(dv):
            continue
        k=a+np.argmax(dv[a:b])
        if k<=a+2 or k>=b-3 or dv[k]<threshold or k<80:
            continue
        f=k-(v[k]-v[k-80:k].min())/dv[k]
        picked.append((k,i,f,j))
    if len(picked)<6:
        return empty
    k,i,f,j = np.asarray(picked).T
    delays = 2*np.column_stack((k-i,f-i))
    med = np.median(delays, axis=0)
    spread = np.median(abs(delays-med), axis=0)
    if spread.max()>20:
        return empty
    rr = np.median(np.diff(peaks))
    next_rr = np.r_[np.diff(peaks),np.nan][j.astype(int)]
    n_adjacent = np.isfinite(next_rr).sum()
    crossed = ((k-i)>=next_rr).sum()/n_adjacent if n_adjacent else np.nan
    duplicates = 1-len(np.unique(k))/len(k)
    return med[0], spread[0], med[0]/(2*rr), crossed, duplicates, len(k)

def inputs(source, pairs):
    if source in ('bcn','mover'):
        return (*r.recover(source,pairs), True)
    cache = ROOT/'analysis'/'work'/'collisions'/'direction'/'relation'
    arr = np.empty((len(pairs),2,2,1000), dtype=np.float32)
    for (site,case), group in pairs.groupby(['dataset','case']):
        with np.load(cache/f'{site}_{case}.npz') as z:
            ok=group.timing
            times=group.loc[ok,['start','end']].to_numpy()
            pos=np.searchsorted(z['t'],times)
            np.testing.assert_array_equal(z['t'][pos],times)
            arr[group.index[ok]]=z['x'][pos]
            if (~ok).any():
                arr[group.index[~ok]]=np.load(ROOT/'joint_audit'/'tmp'/'extra_input.npy')
    return resample_poly(arr[:,:,0],5,1,axis=-1), resample_poly(arr[:,:,1],5,1,axis=-1), False

def run():
    original = score(read())
    live = score(data_live())
    outputs = []
    start = 0
    r.T = HERE
    for source in SOURCES:
        pairs = r.keys(source)
        sl = slice(start,start+len(pairs))
        actual = live.iloc[sl].reset_index(drop=True)
        record = original.iloc[sl].reset_index(drop=True)
        with np.load(T/f'{source}_minute.npz') as file:
            record_values=file['values'][:,:,2]
        start += len(pairs)
        if source in ('bcn','mover'):
            r.T = HERE
        e,p,exact=inputs(source,pairs)
        print(source, len(e), 'raw' if exact else 'reconstructed 100 Hz', flush=True)
        features=np.full((len(e),2,18),np.nan)
        loc=np.full((len(e),2,2,6),np.nan)
        corr=pairs['corr'].to_numpy().copy() if 'corr' in pairs else np.empty(len(e))
        if source=='bcn':
            for sid,group in pairs.groupby('subject',sort=False):
                with np.load(r.B/'cache'/f'{int(sid)}.npz') as z:
                    corr[group.index]=z['corr']
        for row in range(len(e)):
            centers=record.center.iloc[row], actual.center.iloc[row]
            for w in range(2):
                features[row,w]=optical_features(p[row,w])
                v=r.pat['slopes'](p[row,w])
                dv=np.gradient(v)
                z=r.sosfiltfilt(r.E,e[row,w].astype(float))
                rh=r.pat['beats'](z)
                threshold=.45*np.quantile(dv,.975)
                for k,c in enumerate(centers):
                    loc[row,k,w]=landmarks(rh,dv,threshold,c,v)
        if exact:
            np.testing.assert_array_equal(loc[:,0,:,0],record_values)
            np.testing.assert_array_equal(loc[:,1,1,0]-loc[:,1,0,0],actual.delay)
        else:
            features[:,1,0]=pairs.damp.to_numpy()
            features[:,0,0]=0
        diff=features[:,1]-features[:,0]
        out=actual[['site','unit','up','decide','PAT','delay','CNN','ResNet']].copy()
        out['record_decide']=record.decide
        out['record_PAT']=record.PAT
        out['eligible']=record.after&actual.after
        out['exact']=exact
        out['corr']=corr
        for k,name in enumerate(('record','live')):
            u=loc[:,k]
            out[f'{name}_replay']=u[:,1,0]-u[:,0,0]
            out[f'{name}_spread']=np.hypot(u[:,0,1],u[:,1,1])
            out[f'{name}_ratio']=np.max(u[:,:,2],axis=1)
            out[f'{name}_cross']=np.max(u[:,:,3],axis=1)
            out[f'{name}_duplicate']=np.max(u[:,:,4],axis=1)
        for k in range(diff.shape[1]):
            out[f'ppg{k}']=diff[:,k]
        outputs.append(out)
        print(source, 'replayed', flush=True)
    pd.concat(outputs,ignore_index=True).to_csv(HERE/'derived_private.csv',index=False)

if __name__=='__main__':
    run()
