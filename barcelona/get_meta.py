from pathlib import Path
import requests
P=Path(__file__).resolve().parent
ROOT='https://physionet.org/files/barcelona-sicu-signals/1.0.0/'
if __name__=='__main__':
    for name in ['metadata.csv','README.md','SHA256SUMS.txt','LICENSE.txt']:
        with requests.get(ROOT+name,stream=True,timeout=(15,40)) as r:
            print(name,r.status_code,r.headers.get('Content-Type'),r.url,r.headers.get('Content-Length'),flush=True)
            if r.status_code==200:
                b=r.raw.read(2_000_000,decode_content=True)
                assert len(b)<2_000_000
                print(b[:230],flush=True)
                if b'<html' not in b[:400].lower():(P/('bcn_'+name)).write_bytes(b)
