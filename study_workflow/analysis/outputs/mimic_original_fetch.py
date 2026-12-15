"""Read first 32 minutes per record from the original open MIMIC database."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests
import numpy as np
import pandas as pd
import wfdb
from scipy.signal import resample_poly
from vital_acquire import ROOT

BASE='https://physionet.org/files/mimicdb/1.0.0/'
DEST=ROOT/'mimic_original'

def physical_channels(base,seg,idx):
    # The original database interleaves 12-bit samples, including four per ECG frame.
    if set(seg.fmt)=={'212'} and len(set(seg.file_name))==1 and not any(seg.byte_offset or []):
        data=np.fromfile(base.parent/seg.file_name[0],dtype=np.uint8)
        triples=data[:len(data)//3*3].reshape(-1,3).astype(np.int16)
        samples=np.empty(2*len(triples),dtype=np.int16)
        samples[::2]=triples[:,0]+((triples[:,1]&15)<<8)
        samples[1::2]=triples[:,2]+((triples[:,1]>>4)<<8)
        samples=(samples^2048)-2048
        widths=seg.samps_per_frame
        frames=samples[:seg.sig_len*sum(widths)].reshape(seg.sig_len,sum(widths))
        for i in idx:
            start=sum(widths[:i])
            digits=frames[:,start:start+widths[i]].ravel()
            signal=(digits.astype(float)-seg.baseline[i])/seg.adc_gain[i]
            signal[digits==-2048]=np.nan
            yield signal,widths[i]
    else:
        rec=wfdb.rdrecord(str(base),smooth_frames=False)
        for i in idx:yield rec.e_p_signal[i],rec.samps_per_frame[i]
def fetch(key):
    f=DEST/key
    if not f.exists():
        for attempt in range(3):
            try:
                r=requests.get(BASE+key,timeout=45)
                r.raise_for_status()
                f.parent.mkdir(parents=True,exist_ok=True)
                f.write_bytes(r.content)
                break
            except requests.RequestException:
                if attempt==2: raise
    return f

def process(rid):
    rid=rid.strip('/')
    out=DEST/'vital_arrays'/f'{int(rid)}_{int(rid)}.npz'
    try:
        h=wfdb.rdheader(str(fetch(f'{rid}/{rid}.hea').with_suffix('')))
        segments=zip(h.seg_name,h.seg_len) if hasattr(h,'seg_name') else [(rid,h.sig_len)]
        buf=np.full((3,32*60*500),np.nan,dtype=np.float32)
        pos=0
        matched=0
        for name,n in segments:
            if pos>=buf.shape[1]:break
            end=min(buf.shape[1],pos+round(n*500/h.fs))
            if name!='~' and n:
                base=fetch(f'{rid}/{name}.hea').with_suffix('')
                seg=wfdb.rdheader(str(base))
                labels=[x.upper() for x in seg.sig_name]
                pref=[['II','I','V','III','MCL1','AVF','ECG'],['PLETH','PLE','PLET'],['ABP','ART']]
                idx=[next((labels.index(k) for k in choices if k in labels),None) for choices in pref]
                if None not in idx:
                    for fname in set(seg.file_name[i] for i in idx):fetch(f'{rid}/{fname}')
                    for j,(sig,spf) in enumerate(physical_channels(base,seg,idx)):
                        fs=int(seg.fs*spf)
                        # Interpolate only between adjacent native samples. Preserve gaps.
                        grid=np.arange(end-pos)*fs/500
                        buf[j,pos:end]=np.interp(grid,np.arange(len(sig)),sig)
                    matched+=1
            pos=end
        if matched: np.savez_compressed(out,e=buf[0],p=buf[1],a=buf[2])
        return rid,matched,''
    except Exception as exc:return rid,0,repr(exc)

if __name__=='__main__':
    (DEST/'vital_arrays').mkdir(parents=True,exist_ok=True)
    ids=fetch('RECORDS').read_text().split()
    with ThreadPoolExecutor(6) as pool:
        audit=list(pool.map(process,ids))
    df=pd.DataFrame(audit,columns=['record','segments','error'])
    df.to_csv(DEST/'acquisition.csv',index=False)
    print(df.to_string(index=False))
