"""Matched ordinary classifiers. Prediction is separate from role-based scoring."""
import os,time,sys
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from bciaut_matching import check,JOBS,name,VIEWS,WAVES,OUT as LOCK,graphs,digest
from bciaut_blind import reference
from bciaut_scores import OUT as FIXED
from won_blind import log_odds
from independent_net import network,SEEDS,BATCH,EPOCHS
from prompt_calibration import calibrate
from rotation_decomposition import save

OUT=BASE/'s559out'


def setup():
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def dense_fit(x,y,query,seed):
    import torch
    from torch.nn.functional import cross_entropy
    torch.manual_seed(seed)
    X=torch.from_numpy(x)
    Y=torch.from_numpy(y.astype(np.int64))
    model=network(X.shape[1],X.shape[2])
    weight=torch.tensor([1.,7.])
    opt=torch.optim.Adam(model.parameters(),lr=.001,eps=1.e-7,foreach=False)
    curve=[]
    for epoch in range(EPOCHS):
        model.train()
        order=torch.randperm(len(x));loss=0.;count=0.
        for start in range(0,len(x),BATCH):
            i=order[start:start+BATCH]
            opt.zero_grad(set_to_none=True)
            pred=model(X[i])
            obj=cross_entropy(pred,Y[i],weight=weight)
            obj.backward()
            opt.step()
            model.project()
            size=float(weight[Y[i]].sum())
            count+=size;loss+=float(obj.detach())*size
        curve.append(loss/count)
    if not np.isfinite(curve).all():raise FloatingPointError('training loss')
    model.eval()
    with torch.inference_mode():
        logits=torch.cat([model(u)for u in torch.from_numpy(query).split(128)])
        score=(logits[:,1]-logits[:,0]).numpy()
    return score,np.array(curve),{k:z.detach().cpu().numpy().copy()for k,z in model.state_dict().items()}


def mask(links,n,train,y):
    """Graph contact with a positive member of the designated training set only."""
    pos=np.zeros(n,bool);pos[train]=y
    i,j=links[:,:2].T
    hit=np.zeros(n,bool)
    hit[i[pos[j]]]=True;hit[j[pos[i]]]=True
    return hit


def ordinary(f):
    with np.load(LOCK/'plans'/f)as plans:
        train=plans['train'];query=plans['test'].ravel();lab=plans['labels']
    with np.load(VIEWS/f)as views:
        x=np.concatenate([views[k+'_x']for k in ('train','test')])
    calls,_=graphs(f)
    full=calls['whole']['edges']
    short=full[full[:,2]<=196]
    with np.load(FIXED/'scores'/f)as z:
        beta=z['official_beta'][0,0]
        official=z['official'][:,0]
    y=reference(f,'train')['y']
    gap=len(y)
    b=mask(short,len(x),np.arange(gap),y)[:gap]
    beta200=log_odds(y,~b)if b.any() and not b.all()else 0.
    r=dict(beta=beta,beta200=beta200,official=official[query-gap])
    for i,tr in enumerate(train):
        w,err=calibrate(x[tr],lab)
        r[f'w{i}']=w;r[f'err{i}']=err
        r[f'oas{i}']=x[query]@w
        for label,edges in [('all',full),('crop',short)]:
            r[f'{label}{i}']=mask(edges,len(x),tr,lab)[query]
    save(OUT/'linear'/f,**r)


def one(job):
    p,v,pilot=job
    f=name(p,v)
    ordinary(f)
    with np.load(LOCK/'plans'/f)as a:train=a['train'];query=a['test'].ravel();lab=a['labels']
    with np.load(WAVES/f)as a:x=a['x']
    seeds=SEEDS[:1]if pilot else SEEDS
    for seed in seeds:
        for arm in (0,1):
            dest=OUT/'neural'/f'{seed}-{arm}'/f
            if dest.exists():
                with np.load(dest)as a:
                    assert a['score'].shape==(len(query),) and a['curve'].shape==(EPOCHS,)
                continue
            t=time.monotonic()
            z,loss,state=dense_fit(x[train[arm]],lab,x[query],seed)
            save(dest,score=z,curve=loss,**state)
            print('fit',p,v,seed,arm,len(z),round(time.monotonic()-t,2),flush=True)


def stamp(stage):
    nn=[p for p in (OUT/'neural').glob('*/*.npz')if (int(p.stem)<7)==(stage=='pilot')]
    oa=[p for p in (OUT/'linear').glob('*.npz')if (int(p.stem)<7)==(stage=='pilot')]
    return [dict(model=m,**digest(arr))for m,arr in [('oas',oa),('eegnet',nn)]]


def run(pilot=False):
    if pilot:
        setup()
        one((1,1,True))
        print('engineering check',stamp('pilot'),flush=True)
        return
    check()
    work=[(p,v,False)for p,v in JOBS if p!=1]
    with ProcessPoolExecutor(3,mp_context=get_context('spawn'),initializer=setup)as pool:
        list(pool.map(one,work))
    d=stamp('held')
    assert [r['files']for r in d]==[98,588]
    tab(559,'seal',d);print(d,flush=True)


if __name__=='__main__':run('pilot'in sys.argv)
