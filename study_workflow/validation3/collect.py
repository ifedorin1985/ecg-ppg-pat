from get_meta import P
import random, hashlib, csv, requests, concurrent.futures, time, threading
DATA=P/'bcn'
DATA.mkdir(exist_ok=True)
BASE='https://physionet-open.s3.amazonaws.com/barcelona-sicu-signals/1.0.0/'
sha={q[1]:q[0] for line in (P/'bcn_SHA256SUMS.txt').read_text().splitlines() if len(q:=line.split())==2}
meta=P/'bcn_metadata.csv'
assert hashlib.sha256(meta.read_bytes()).hexdigest()==sha['metadata.csv']
rows=[v for v in csv.DictReader(meta.open()) if 1920<=float(v['duration_seconds'])<=10800 and int(v['n_waveform_tracks'])>=3]
assert len(rows)==1434
sel=random.Random(211).sample(rows,400)
assert sum(float(r['file_size_mb'])*1048576+32768 for r in sel)<3e9
env=threading.local()
def fetch(row):
    path='vitals/'+row['filename']
    f=DATA/row['filename']
    if f.exists() and hashlib.sha256(f.read_bytes()).hexdigest()==sha[path]:return True
    if not hasattr(env,'s'):env.s=requests.Session()
    limit=int(float(row['file_size_mb'])*1048576)+32768
    for i in range(4):
        try:
            with env.s.get(BASE+path,stream=True,timeout=(12,70),allow_redirects=False) as r:
                if r.status_code!=200:raise ValueError(r.status_code)
                b=r.raw.read(limit+1)
                if len(b)>limit or hashlib.sha256(b).hexdigest()!=sha[path]:raise ValueError('size or checksum')
            tmp=f.with_suffix('.part');tmp.write_bytes(b);tmp.replace(f)
            return True
        except Exception as err:
            if i==3:print('failed',row['session_id'],type(err).__name__,str(err)[:90],flush=True)
            time.sleep(2+i)
    return False
if __name__=='__main__':
    print('plan',hashlib.sha256((P/'plan.md').read_bytes()).hexdigest(),'sample',len(sel),flush=True)
    with (P/'selection.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(sel[0]));w.writeheader();w.writerows(sel)
    t=time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        n=0
        for count,ok in enumerate(pool.map(fetch,sel),1):
            n+=ok
            if count in (1,5) or count%25==0:print(n,'of',count,'elapsed seconds',round(time.monotonic()-t),flush=True)
    (P/'transfer_done.txt').write_text(str(n))
