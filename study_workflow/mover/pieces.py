from pathlib import Path
import tarfile,io,gzip,time,re
O=Path('mover/final')
class ReadPieces(io.RawIOBase):
    def __init__(self,src,limit=500,wait=0):
        self.src=src; self.limit=limit; self.wait=wait; self.i=0; self.f=None; self.bytes=0
    def readable(self):return True
    def readinto(self,b):
        while self.i<self.limit or self.f is not None:
            if self.f is None:
                f=O/f'{self.src}_{self.i:04}.gzpart'
                start=time.monotonic()
                while not f.exists():
                    if time.monotonic()-start>self.wait:return 0
                    time.sleep(1)
                self.i+=1
                self.f=f.open('rb')
            n=self.f.readinto(b)
            if n:
                self.bytes+=n
                return n
            self.f.close()
            self.f=None
        return 0
def archive(src,limit=500,wait=0):
    raw=ReadPieces(src,limit,wait)
    try:
        with gzip.GzipFile(fileobj=io.BufferedReader(raw,1024*256)) as fid, tarfile.open(fileobj=fid,mode='r|',bufsize=256*1024) as tar:
            for m in tar:
                if m.isfile():yield m,tar
    except (tarfile.ReadError,EOFError):
        if raw.bytes%16777216:raise
if __name__=='__main__':
    for s in ('sis','e2','e3','e1'):
        num=0; seen={}
        mask=lambda v:re.sub('[0-9]','0',re.sub('[A-Za-z]','x',v))
        for m,t in archive(s,3):
            if not m.name.endswith('.xml'):continue
            b=t.extractfile(m).read()
            p=m.name.split('/')
            key=(tuple(p[:-1]),b'PLETH' in b)
            if key not in seen and len(seen)<6:
                seen[key]=1
                print(s,num,mask(m.name),len(b),key[1],mask(b[:180].decode(errors='replace')),re.sub(r'=".*?"','="..."',b[:370].decode(errors='replace'))[:160])
            num+=1
    for m,t in archive('meta'):
        print(m.name,m.size,t.extractfile(m).readline()[:300])
