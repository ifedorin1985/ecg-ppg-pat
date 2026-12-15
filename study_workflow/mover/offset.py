"""Cohort offset from ECG/PPG only, before direction evaluation."""
from decode import *
W=O/'windows'
def readrows():
    data=defaultdict(list)
    stats=Counter()
    for src in ['e1','e2','e3','sis']:
        for line in (O/f'{src}.index').read_text().splitlines():
            row=json.loads(line)
            if row.get('case'):data[('SIS' if src=='sis' else 'EPIC',row['case'])].append(row)
            else:stats['no_link']+=1
    return data,stats
def monitor(data,save=False):
    out={}
    for group in ('EPIC','SIS'):
        lags=[];art=[];el=[];w=0;counts=[]
        for (source,case),rows in data.items():
            if source!=group:continue
            lag=[];a=[];c=0
            for r in rows:
                if 'raw' not in r or not (W/r['raw']).exists():continue
                with np.load(W/r['raw']) as g:
                    lag.extend(g['delay']);a.extend(g['art']);counts.append(g['audit']);c+=len(g['t'])
            if lag:
                lags.append(float(np.median(lag)));art.append(float(np.nanmedian(a)));el.append(c)
            w+=c
        out[group]=lags
        print(group,'ECG->max dPPG',np.round(lags),'ECG->ART',np.round(art),'eligible windows',el,'total',w,'flow',np.sum(counts,0))
    all_lags=out['EPIC']+out['SIS']
    if all_lags:
        center=int(np.rint(np.median(all_lags)/10))*10
        print('unlabeled median',np.median(all_lags),'rounded monitor offset ms',center)
        if save:
            assert all(int((O/f'{s}.complete').read_text())==2**31 for s in ['e1','e2','e3','sis'])
            assert all((W/r['raw']).exists() for rows in data.values() for r in rows if 'raw' in r)
            (O/'offset.json').write_text(json.dumps(dict(center_ms=center,rule='median of unit medians, nearest 10 ms; R to largest PPG upslope within RR, >=6 beats MAD <=20 ms, no pressure label or accuracy',n=len(all_lags),group_median_ms={k:float(np.median(x)) for k,x in out.items() if x}),indent=2))
if __name__=='__main__':monitor(readrows()[0],'save' in sys.argv)
