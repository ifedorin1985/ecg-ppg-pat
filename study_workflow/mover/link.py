from pieces import *
from collections import Counter,defaultdict
from datetime import datetime
import csv
def sis_meta():
    gen=archive('meta'); m,t=next(gen)
    rows=csv.DictReader(io.StringIO(t.extractfile(m).read().decode('cp1252',errors='replace')))
    return {row['PID'].lower():(row['OR_start'],row['OR_end']) for row in rows}
def mask(v):return re.sub('[0-9]','0',re.sub('[A-Za-z]','x',v))
def timeof(b):return datetime.fromisoformat(re.search(b' datetime="(.*?)"',b).group(1).decode().strip("Z"))
if __name__=='__main__':
    lookup=sis_meta()
    print('PID',len(lookup),Counter(map(len,lookup)),mask(str(next(iter(lookup.items())))))
    for src in ['sis','e2','e1','e3']:
        lengths=Counter(); times=defaultdict(list); n=Counter();tot=0
        try:
            for m,t in archive(src,6):
                if not m.name.endswith('.xml'):continue
                b=t.extractfile(m).read()
                p=m.name.split('/')
                if tot==0:print(src,mask(m.name),[len(x) for x in p])
                tot+=1
                dt=timeof(b)
                n['xml']+=1
                if b'PLETH' in b:n['ppg']+=1
                pid=p[-2].lower()
                if pid in lookup:n['hit']+=1
                times[pid].append(dt)
        except (EOFError,tarfile.ReadError):pass
        print(src,n,len(times))
        if src=='sis':
            for k,v in list(times.items())[:2]:
                if k in lookup:print('match',mask(str(lookup[k])),(max(v)-min(v)).total_seconds()/60)
        else:
            for k,v in list(times.items())[:2]:
                print('span hrs',(max(v)-min(v)).total_seconds()/3600,'unique dates',len({q.date() for q in v}),'most common gap',Counter((b-a).total_seconds() for a,b in zip(sorted(v),sorted(v)[1:])).most_common(6))

