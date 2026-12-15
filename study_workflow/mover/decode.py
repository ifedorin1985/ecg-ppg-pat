"""Extract only jointly sampled ECG/optical/arterial data from a bounded set of MOVER v2 bytes."""
from pieces import *
from link import sis_meta,timeof
import sys, numpy as np, csv, hashlib, base64, json
from collections import Counter,defaultdict
from datetime import datetime
import xml.etree.ElementTree as ET
DIR=O/'decoded'
DIR.mkdir(exist_ok=True)
def hid(k):return hashlib.sha256(k.encode()).hexdigest()[:20]
def linkage():
    ids=defaultdict(set)
    with (O/'ep_map.csv').open() as f:
        for row in csv.DictReader(f):
            p,r=row['PAT_ID'].lower(),row['MRN'].lower()
            if len(p)==len(r)==16:ids[p].add(r)
    out={k:hid('epic:'+next(iter(v))) for k,v in ids.items() if len(v)==1}
    return out,{k:hid('sis:'+k) for k in sis_meta() if len(k)==16}
def identify(src,path,links):
    if src=='sis':return links[1].get(path.split('/')[-2].lower())
    return links[0].get(path.split('/')[-1].split('-')[0][:-2].lower())
def packets(payload):
    times=[];y=[];h=[];invalid=0
    # cpc timestamps are quantized to seconds and can repeat. Retain packet boundaries in the cache.
    groups=('ECG1','PLETH','INVP1')
    for block in ET.fromstring(payload).iter('cpc'):
        waves={}
        for mg in block.iter('mg'):
            name=mg.get('name')
            if name not in groups:continue
            fields={q.get('name'):q.text for q in mg.iter('m')}
            if not fields.get('Wave'):continue
            hz,gain,offset=int(fields['Hz']),float(fields['Gain']),float(fields['Offset'])
            x=np.frombuffer(base64.b64decode(fields['Wave']),dtype='<i2')
            if hz!=(300 if name=='ECG1' else 100) or offset!=0 or gain!=(.01 if name=='INVP1' else 1.) or len(x)!=int(fields['Points']):continue
            waves[name]=x
        if len(waves)<3:
            invalid+=bool(waves)
            continue
        e,p,a=[waves[k] for k in groups]
        if len(e)!=3*len(p) or len(a)!=len(p) or len(p) not in range(80,121):
            invalid+=1; continue
        times.append(datetime.fromisoformat(block.get('datetime').strip('Z')))
        h.append(len(p));y.append(np.column_stack([e.reshape(-1,3),p,a]))
    if not times:return None
    dt=np.array([(t-datetime(2000,1,1)).total_seconds() for t in times])
    return dt,np.array(h),np.vstack(y),invalid
def run(src,limit,wait):
    links=linkage()
    counts=Counter(); started=time.monotonic()
    index=O/f'{src}.index'
    cache={}
    if index.exists():
        with index.open() as f:
            for line in f:
                row=json.loads(line);cache[row['num']]=row
    stream=ReadPieces(src,limit,wait)
    with index.open('a',buffering=1) as f:
        try:
            with gzip.GzipFile(fileobj=io.BufferedReader(stream,1024*256)) as fid, tarfile.open(fileobj=fid,mode='r|',bufsize=256*1024) as tar:
                for m in tar:
                    if not m.isfile() or not m.name.endswith('.xml'): continue
                    counts['xml']+=1
                    i=counts['xml']
                    if i in cache:continue
                    case=identify(src,m.name,links)
                    row=dict(num=i,case=case)
                    if not case:counts['nolink']+=1
                    elif m.size>64*1024**2:counts['huge']+=1
                    else:
                        payload=tar.extractfile(m).read()
                        if all(x in payload for x in [b'PLETH',b'ECG1',b'INVP1']):
                            counts['three']+=1
                            row.update(three=1)
                            try:q=packets(payload)
                            except (ET.ParseError,ValueError):q=None;counts['badxml']+=1
                            if q is not None:
                                dt,h,y,invalid=q
                                row.update(start=dt[0],end=dt[-1],n=len(h),bad=invalid,ngap=int((np.abs(np.diff(dt)-1)>1.01).sum()))
                                valid=((y[:,4]>=2500)&(y[:,4]<=25000)).sum()
                                row.update(pressure=int(valid))
                                # At least 10 s within physical pressure bounds must exist to support any window.
                                if valid>=1000:
                                    counts['plausible']+=1
                                    path=DIR/f'{src}_{i}.npz'
                                    if sum(x.stat().st_size for x in DIR.glob('*.npz'))+y.nbytes>3_000_000_000:raise RuntimeError('decoded quota reached')
                                    np.savez(path,dt=dt,h=h,y=y)
                                    row.update(raw=path.name)
                    f.write(json.dumps(row)+'\n')
                    if i%250==0:print(src,counts,flush=True)
        except (tarfile.ReadError,EOFError):
            if stream.bytes!=limit*16777216:raise
    print('completed',src,stream.bytes,counts,round(time.monotonic()-started,1),flush=True)
    (O/f'{src}.complete').write_text(str(stream.bytes))
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 600)
