"""Commit monitor offset prior to evaluation. Synchronize all downloaded chunks before scoring."""
from offset import *
for _ in range(180):
    if all((O/f'{s}.complete').exists() and int((O/f'{s}.complete').read_text())==2**31 for s in ['e1','e2','e3','sis']):
        data,stats=readrows()
        if all((W/r['raw']).exists() for rows in data.values() for r in rows if 'raw' in r):break
    time.sleep(2)
else:raise RuntimeError('Not all inputs ready')
# Refresh cached timestamps from the corresponding accepted packets.
for file in W.glob('*.npz'):
    with np.load(file) as g:vals={k:g[k] for k in g.files}
    with np.load(DIR/file.name) as packets:
        first=np.r_[0,np.cumsum(packets['h'])[:-1]]
        pos=np.searchsorted(first,vals['idx'])
        assert np.array_equal(first[pos],vals['idx'])
        times=packets['dt'][pos]
    if not np.array_equal(times,vals['t']):
        vals['t']=times
        temp=file.with_suffix('.tmp.npz')
        np.savez(temp,**vals)
        temp.replace(file)
monitor(data,True)
from test_mover import test
test()
from verify import verify
verify()
