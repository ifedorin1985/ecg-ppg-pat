"""Evaluate complete ensembles without training on test signals. Save scores locally."""
from core import *
from external import external,O
from relative import relative_lags,relative_head
NEW=['center','relative','relative_nce','aug']
ALL=['fusion','relation','anchor']+NEW
OFF={'MIMIC':29,'Queensland':53,'EPIC':33,'SIS':33}
LOCAL=DIR/'local'
LOCAL.mkdir(exist_ok=True)
def corrected(x,d):
    y=x.clone()
    for key,v in OFF.items():
        ix=np.where(d.dataset==key)[0]
        y[ix,:,0]=x[ix,:,0].roll(v,-1)
    return y
def load(kind,seed):
    if kind in ['relation','anchor','fusion']:
        model=Model(kind!='fusion')
        path=R/f'{"fusion" if kind=="fusion" else "relation"}_{seed}.pt'
    else:
        model=make(kind)
        path=WEIGHTS/f'{kind}_{seed}.pt'
    model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    model.eval().requires_grad_(False)
    assert sum(p.numel() for p in model.parameters())==(588 if kind=='fusion' else 3244)
    return model,hashlib.sha256(path.read_bytes()).hexdigest()
def prepared(model,x):
    return [torch.cat(group) for group in zip(*(features(model,b) for b in x.split(64)))]
def predict(model,x):
    return torch.cat([model(b) for b in x.split(64)])
def calc(kind,model,base,cc,r,a,b):
    if kind=='fusion':return base
    if kind in ['relative','relative_nce']:
        # ECG translated by (a,b) shifts the full relative correlation by a-b.
        return relative_head(model,base,r.roll(a-b,-1))
    moved=torch.stack([cc[:,0].roll(-a,-1),cc[:,1].roll(-b,-1)],1)
    return head(model,base,moved,kind in ['anchor','center'])
@torch.inference_mode()
def evaluate(kind,seed,x,d,cal):
    net,digest=load(kind,seed)
    fixed=kind in ['relation','aug']
    z=cal if fixed else x
    base,cc=prepared(net,z)
    r=relative_lags(cc) if kind.startswith('relative') else None
    scores={}
    def roll(a,b):
        return calc(kind,net,base,cc,r,a,b)
    scores['plain']=roll(0,0)
    scores['no_offset']=predict(net,x) if fixed else scores['plain']
    for k in (2,5,10):
        for a,b in [(k,k),(-k,-k),(k,-k),(-k,k)]:scores[f's{a}_{b}']=roll(a,b)
    fail={}
    subset=np.unique(np.r_[np.arange(0,len(x),13),[0,912,913,1031,1032,len(x)-1]])
    def direct(xx):
        if kind!='anchor':return predict(net,xx)
        return head(net,*prepared(net,xx),True)
    for a,b in [(0,0),(5,5),(5,-5),(-10,10)]:
        q=direct(move(z[subset],a,b))
        fail[f'direct_{a}_{b}']=float((roll(a,b)[subset]-q).abs().max())
    fail['swap']=float((direct(z[subset].flip(1))+scores['plain'][subset]).abs().max())
    if not fixed:
        fail['common']=float((scores['plain']-scores['s5_5']).abs().max())
        fail['direct_real_offsets']=float((direct(cal[subset])-scores['plain'][subset]).abs().max())
    if kind in ['relation','fusion','anchor']:
        old=pd.read_csv(OUT/'relation_logits.csv')
        prev=pd.read_csv(O/'scores.csv')
        col=f'{kind}_{seed}'
        if kind!='anchor':
            fail['archived_legacy']=float(np.max(np.abs(scores['plain'].numpy()[:len(old)]-old[col].values)))
        fail['archived_mover']=float(np.max(np.abs(scores['plain'].numpy()[len(old):]-prev[col].values)))
    assert max(fail.values())<.001,fail
    assert all(torch.isfinite(s).all() for s in scores.values())
    np.savez(LOCAL/f'{kind}_{seed}.npz',**{k:v.numpy() for k,v in scores.items()})
    print(kind,seed,'checked, largest error',round(max(fail.values()),7),flush=True)
    return dict(model=kind,seed=seed,sha256=digest,n_direct_checks=len(subset),checks=fail)
def run(kinds):
    d,x=external()
    cal=corrected(x,d)
    d.to_csv(LOCAL/'test_keys.csv',index=False)
    for kind in kinds:
        logs=[evaluate(kind,seed,x,d,cal) for seed in SEEDS]
        (LOCAL/f'{kind}_audit.json').write_text(json.dumps(logs,indent=2))
if __name__=='__main__':run(sys.argv[1:] or ALL)
