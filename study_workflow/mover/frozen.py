"""Load six VitalDB checkpoints, recover prior test predictions and run a separate shared-anchor ablation."""
from pathlib import Path
import sys, hashlib, json
sys.path.insert(0,str(Path("analysis/outputs").resolve()))
from relation_train import Model,R,SEEDS,inputs,predict,OUT,torch,pd,np
from torch.nn import functional as F
from pieces import O
torch.set_num_threads(3)
def load():
    nets={}
    manifest={}
    for kind in ('fusion','relation'):
        nets[kind]=[]
        for seed in SEEDS:
            name=R/f'{kind}_{seed}.pt'
            model=Model(kind=='relation')
            model.load_state_dict(torch.load(name,map_location='cpu',weights_only=True),strict=True)
            nets[kind].append(model.eval().requires_grad_(False))
            manifest[name.name]=dict(sha256=hashlib.sha256(name.read_bytes()).hexdigest(),parameters=sum(p.numel() for p in model.parameters()))
    (O/'weights.json').write_text(json.dumps(manifest,indent=2))
    return nets
def features(net,x):
    n=len(x)
    e,p=x.flatten(0,1).unbind(1)
    z=net.enc(torch.stack([e,e.abs(),p,5*(p-p.roll(1,-1))],1))
    m=z.mean(-1);sd=z.std(-1,unbiased=False)
    pool=torch.cat([m,sd],1).reshape(n,2,-1)
    base=net.head((pool[:,1]-pool[:,0])*10).flatten()
    a,b=((z-m[...,None])/(sd[...,None]+1e-5)).chunk(2,1)
    cc=torch.fft.irfft(torch.fft.rfft(a).conj()*torch.fft.rfft(b),n=1000)/1000
    return base,cc.reshape(n,2,4,1000)
def head(net,base,cc,anchor):
    # Full-circle joint energy, identical for A,B and symmetric under swapping them.
    # A common roll rotates the energy. Gather the SAME 41 positions in each window.
    origin=cc.square().sum((1,2)).argmax(-1) if anchor else torch.zeros(len(cc),dtype=torch.long)
    ix=(origin[:,None]+torch.arange(-20,21))%1000
    local=cc.gather(3,ix[:,None,None,:].expand(-1,2,4,-1))
    q=F.softmax(12*local,dim=-1).reshape(len(cc),2,-1)
    v=(q[:,1]-q[:,0])*5
    return base+(net.lag(v)-net.lag(-v)).flatten()/2
def move(x,a,b):
    y=x.clone()
    for j,k in enumerate((a,b)):y[:,j,0]=x[:,j,0].roll(k,-1)
    return y
@torch.inference_mode()
def score(nets,x):
    scores={}
    for seed,model in zip(SEEDS,nets['fusion']):
        raw=predict(model,x);scores[f'fusion_{seed}']=raw
        assert np.max(abs(raw-predict(model,move(x[:len(raw)],5,-5))))<1e-4
    for seed,net in zip(SEEDS,nets['relation']):
        stats=[features(net,batch) for batch in x.split(64)]
        base,cc=[torch.cat(t) for t in zip(*stats)]
        for a,b in [(0,0)]+[(a,b) for k in (2,5,10) for a,b in [(k,k),(-k,-k),(k,-k),(-k,k)]]:
            adjusted=torch.stack([cc[:,0].roll(-a,-1),cc[:,1].roll(-b,-1)],1)
            for mode in ['relation','anchor']:
                key=mode if a==b==0 else ('' if mode=='relation' else 'anchor_')+f's{a}_{b}'
                scores[f'{key}_{seed}']=head(net,base,adjusted,mode=='anchor').numpy()
        # Direct shift and raw forward pass controls (not just rotations of the FFT output).
        for a,b in [(0,0),(5,5),(5,-5)]:
            y=move(x,a,b)
            key='relation' if a==b==0 else f's{a}_{b}'
            actual=predict(net,y)
            assert np.max(np.abs(actual-scores[f'{key}_{seed}']))<1e-4
            if a==b and a:
                check=torch.cat([head(net,*features(net,part),True) for part in y.split(64)]).numpy()
                assert np.max(abs(check-scores[f'anchor_{seed}']))<1e-4
        swapped=torch.cat([head(net,*features(net,part.flip(1)),True) for part in x.split(64)]).numpy()
        assert np.max(abs(swapped+scores[f'anchor_{seed}']))<1e-4
    return pd.DataFrame(scores)
def correct(d,s):
    return np.where(s==0,.5,(s>0)==d.up)
def summarize(d,scores):
    d=d.reset_index(drop=True).copy()
    acc=lambda key:correct(d,scores[[f'{key}_{seed}' for seed in SEEDS]].mean(axis=1))
    for mode in ['fusion','relation','anchor']:d[mode]=acc(mode)
    d['manual']=correct(d,-d.dpat)
    for k in [2,5,10]:
        for label,sign in [('shared',1),('opposite',-1)]:
            for prefix in ['','anchor_']:
                d[f'{prefix}{label}{k*10}']=(acc(f'{prefix}s{k}_{sign*k}')+acc(f'{prefix}s{-k}_{-sign*k}'))/2
        assert np.allclose(d[f'anchor_shared{k*10}'],d.anchor)
    return d
def replay():
    ref=pd.read_csv(OUT/'relation_logits.csv')
    x=inputs(ref)
    scores=score(load(),x)
    old=[c for c in scores if c in ref]
    assert len(old)==42
    error=np.max(np.abs(ref[old].values-scores[old].values))
    print('archived max logit error',error,flush=True)
    assert error<1e-4
    d=summarize(ref[['dataset','subject','up','dpat']],scores)
    cols=['fusion','relation','manual','shared50','opposite50','anchor','anchor_shared50','anchor_opposite50']
    result=d.groupby(['dataset','subject'])[cols].mean().groupby('dataset').mean()
    print(result.round(4).to_string())
    result.to_csv(O/'replay.csv')
    d.groupby(['dataset','subject'])[cols].mean().reset_index(drop=False).drop(columns=['subject']).to_csv(O/'replay_units.csv',index=False)
    (O/'replay_audit.json').write_text(json.dumps(dict(pairs=len(ref),logits=len(old)*len(ref),max_error=float(error)),indent=2))
if __name__=='__main__':replay()
