"""Supervised contrastive learning of PPG morphology from pulse-pressure transitions."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from scipy.signal import butter,sosfiltfilt,find_peaks
from transition_rank import ROOT,OUT,win

SEEDS=(71,117,208,413,701)
EPOCHS=60
TEMP=0.12
FILTER=butter(3,[.5,8],fs=500,btype='bandpass',output='sos')
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)

def waves(raw):
    x=sosfiltfilt(FILTER,raw.astype(float))
    low,high=np.quantile(x,[.05,.95])
    v=(x-np.median(x))/(high-low)
    peaks=find_peaks(v,distance=150,prominence=.22)[0]
    beats=[np.interp(np.linspace(i,j,64),np.arange(i,j+1),v[i:j+1])
           for i,j in zip(peaks,peaks[1:]) if 165<=j-i<=775]
    return np.asarray(beats) if beats else np.zeros((1,64))

def inputs(df,folder,augment=False):
    rng=np.random.default_rng(1441)
    views=9 if augment else 1
    result=np.empty((views,len(df),3,64),dtype=np.float32)
    for (case,sid),g in df.groupby(['case','subject']):
        stored=case if folder==ROOT/'mimic_original'/'vital_arrays' else sid
        with np.load(folder/f'{case}_{stored}.npz') as f:
            p=f['p']
        for row in g.itertuples():
            for j,t in enumerate((row.A,row.B,row.C)):
                beats=waves(p[t*500:(t+10)*500])
                result[0,row.Index,j]=np.median(beats,axis=0)
                for k in range(1,views):
                    sel=rng.choice(len(beats),int(np.ceil(.75*len(beats))),replace=False)
                    result[k,row.Index,j]=np.median(beats[sel],axis=0)
    assert np.isfinite(result).all()
    return torch.from_numpy(result)

def encoder():
    return nn.Sequential(nn.Linear(64,32),nn.GELU(),nn.Linear(32,16))

def margin(model,x):
    z=F.normalize(model(x),dim=-1)
    # The logit for B is positive when C is closer to A.
    return (z[:,0]*(z[:,2]-z[:,1])).sum(-1)/TEMP

def fit(data,y,late,seed):
    torch.manual_seed(seed)
    net=encoder()
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    weights=torch.where(late,.5/late.float().mean(),.5/(~late).float().mean())
    for epoch in range(EPOCHS):
        idx=torch.randint(len(data),(len(y),3))
        batch=data[idx,torch.arange(len(y))[:,None],torch.arange(3)]
        opt.zero_grad()
        loss=F.binary_cross_entropy_with_logits(margin(net,batch),y,weight=weights)
        loss.backward()
        opt.step()
    return net.eval()

@torch.no_grad()
def predict(models,x):
    out=torch.stack([margin(m,x) for m in models],dim=1)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out[:,0],-margin(models[0],x[:,[0,2,1]]))
    return out.numpy()

def evaluate(name,g,logits):
    y=g.y.to_numpy()
    g=g.copy()
    g['contrast']=win(logits.mean(1),y)
    for j,seed in enumerate(SEEDS):
        g[f'seed_{seed}']=win(logits[:,j],y)
    cols=['contrast','cycle_only','amp','pap']
    allcols=cols+[f'seed_{s}' for s in SEEDS]
    stats=g.groupby('late')[allcols].mean().mean()
    by=g.groupby('subject')[cols].mean()
    by['n']=g.groupby('subject').size()
    ix=pd.MultiIndex.from_product([by.index,[False,True]],names=['subject','late'])
    groups=g.groupby(['subject','late'])
    sums=groups[cols].sum().reindex(ix,fill_value=0).to_numpy().reshape(-1,2,len(cols))
    counts=groups.size().reindex(ix,fill_value=0).to_numpy().reshape(-1,2,1)
    draws=np.random.default_rng(208).integers(len(by),size=(30000,len(by)))
    denom=counts[draws].sum(1)
    ok=(denom>0).all((1,2))
    boot=(sums[draws].sum(1)[ok]/denom[ok]).mean(1)
    print(name,len(g),len(by),'balanced and seeds',stats.round(5).values,'macro',by[cols].mean().round(4).values,'wins',g[cols].sum().values,flush=True)
    for j,k in enumerate(cols[1:],1):
        delta=by.contrast-by[k]
        print(k,'CI',np.quantile(boot[:,0]-boot[:,j],[.025,.975]).round(5),'W/T/L',sum(delta>0),sum(delta==0),sum(delta<0))
    return g,by.reset_index().assign(dataset=name)

def run():
    train=pd.read_csv(OUT/'art_triplet_scores.csv')
    assert len(train)==211 and train.subject.nunique()==25
    x=inputs(train,ROOT/'vital_arrays',True)
    y=torch.tensor(train.correct.eq('B').to_numpy(),dtype=torch.float32)
    late=torch.tensor((train.B.gt(train.C)==train.correct.eq('B')).to_numpy())
    models=[fit(x,y,late,s) for s in SEEDS]
    path=OUT/'vital_contrastive.pt'
    torch.save(dict(states=[m.state_dict() for m in models],seeds=SEEDS,epochs=EPOCHS,temperature=TEMP),path)
    locked=torch.load(path,map_location='cpu',weights_only=True)
    frozen=[]
    for state in locked['states']:
        m=encoder()
        m.load_state_dict(state)
        frozen.append(m.eval().requires_grad_(False))
    print('training accuracy',(predict(frozen,x[0]).mean(1)>0).__eq__(y.numpy()).mean(),flush=True)
    scores=pd.read_csv(OUT/'ppg_ablation_scores.csv')
    results=[];patients=[]
    for name,folder in [('VitalDB',ROOT/'vital_arrays'),('MIMIC',ROOT/'mimic_original'/'vital_arrays'),
                        ('Queensland32',ROOT/'queensland'/'arrays'),('Queensland120',ROOT/'queensland'/'arrays')]:
        g=scores[scores.dataset==name].reset_index(drop=True)
        assert (g.B+g.C==2*g.A).all()
        assert (g.y==((g.pp_B-g.pp_A).abs()>(g.pp_C-g.pp_A).abs())).all()
        test=inputs(g,folder)[0]
        if name=='VitalDB':
            logits=np.empty((len(g),len(SEEDS)))
            for sid in g.subject.unique():
                keep=train.subject.ne(sid).to_numpy()
                mask=g.subject.eq(sid).to_numpy()
                fold=[fit(x[:,keep],y[keep],late[keep],s) for s in SEEDS]
                logits[mask]=predict(fold,test[mask])
        else:
            logits=predict(frozen,test)
        a,b=evaluate(name,g,logits)
        results.append(a);patients.append(b)
    pd.concat(results).to_csv(OUT/'contrastive_scores.csv',index=False)
    pd.concat(patients).to_csv(OUT/'contrastive_patients.csv',index=False)

if __name__=='__main__':run()
