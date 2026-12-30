"""S661. Person-specific reciprocal split. No stimulation timing input to the models."""
import concurrent.futures as cf
from pathlib import Path
from functools import lru_cache
import numpy as np,pandas as pd,sys,json,time,os,hashlib
from independent_net import network,down,SEEDS,EPOCHS,BATCH
from yagan_signal import Y,ROOT,D,BASE,M,FILES,SITES,WIDTH,LIMIT,edf,save,tab,verify,fetch,digest
from yagan_value import arrays
from yagan_match import select
from flash_lda import moments,head,margin
from fold_exposure import predict

PLAN=BASE/'s661plan'
FITS=BASE/'s661fits'
REPLAY=BASE/'s661verify'
PEOPLE=range(2,19)


def signal(i,j,compute):
    root=f'sub-{i}/ses-0/eeg/sub-{i}_ses-0_task-p300_run-{j}'
    for suffix in FILES[:3]:fetch(root+suffix)
    f,t,c=[D/'nm'/(root+suffix)for suffix in FILES[:3]]
    ts=pd.read_csv(t,sep='\t')
    v=ts['sample'].to_numpy(int)
    chunks=np.split(v,np.flatnonzero(np.diff(v)>LIMIT)+1)
    with f.open('rb')as h:size=int(h.read(244)[236:244])*1000
    windows=np.stack([m for m in chunks if len(m)==M and m[-1]+WIDTH<=size])
    if not compute:return windows
    x,scale,_=edf(f,ts,pd.read_csv(c,sep='\t'))
    mat=windows.ravel()[:,None]+np.arange(WIDTH)
    w=np.empty((len(mat),8,WIDTH),np.float32)
    for column,row in enumerate(x):
        z=row[mat].astype(float)
        w[:,column]=(z-z[:,:50].mean(1,keepdims=True))*scale[column]
    return down(w,1000),w.reshape(len(mat),8,16,50).mean(3).reshape(len(mat),128)


def create(i):
    v=arrays(i,'training')
    run=v['run']
    hidden=arrays(i,'hidden')
    answers=arrays(i,'assessment')
    ix=answers['index']
    fold=hidden['fold'][ix]
    assert ix.shape==(len(run),M)
    A=np.random.default_rng([661,i,0])
    B=np.random.default_rng([661,i,1])
    pairs=[]
    t=[]
    for j in np.unique(run):
        pos=np.flatnonzero(run==j)
        assert len(pos)==len(signal(i,j,False))
        t.extend(signal(i,j,False))
        for m,n in zip(pos[::2],pos[1::2]):
            pairs.append([n,m]if A.integers(2)else[m,n])
    ticks=np.array(t)
    ids=np.arange(ix.size).reshape(ix.shape)
    paired=ids[np.asarray(pairs)]
    redacted=np.full(len(answers['y']),-1,np.int8)
    allowed=ix[fold!=0]
    redacted[allowed]=answers['y'][allowed]
    visible=redacted[ix.ravel()]
    train=np.stack(select(visible,paired,B))
    assert np.array_equal(visible[train[0]],visible[train[1]]) and np.all(visible[train]>=0)
    use=np.array(pairs).ravel()
    query=(fold[use]==0)
    bank=np.repeat(np.tile([0,1],len(pairs)),M)[query.ravel()]
    test=ids[use][query]
    assert not np.intersect1d(test,train).size and np.all(visible[test]==-1)
    assert (np.diff(ticks,axis=1)>0).all()
    joined=np.tile([0,1],len(pairs))
    extra=[]
    nearest=[]
    for s in range(2):
        tr=train[s]
        assert set(tr//M)==set(use[joined==s])
        supplied=np.full(len(redacted),-1,np.int8)
        supplied[ix.ravel()[tr]]=visible[tr]
        assert np.all(supplied[hidden['fold']==0]==-1)
        _,force,bad=predict(supplied,hidden['observed'],13,2)
        assert not bad
        extra.append(force[ix.ravel()[test]])
        distance=np.full(len(test),np.inf)
        for j in np.unique(run):
            idx=run[tr//M]==j
            if not idx.any():continue
            q=run[test//M]==j
            u=np.sort(ticks.ravel()[tr[idx]])
            v0=ticks.ravel()[test[q]]
            pos=np.searchsorted(u,v0)
            distance[q]=np.minimum(abs(u[np.maximum(0,pos-1)]-v0),abs(u[np.minimum(pos,len(u)-1)]-v0))
        nearest.append(distance)
    contact=np.array(nearest)<WIDTH
    diag=bank,np.arange(len(test))
    other=1-bank,np.arange(len(test))
    hard=np.array(extra)
    assert not contact[other].any() and not hard[other].any()
    f=PLAN/f'p{i:02d}.npz'
    save(f,train=train,labels=visible[train[0]],test=test,bank=bank,
            contact=contact,hard=hard,use=use,mask=query,run=run)
    return dict(people=1,pairs=len(pairs),excluded=len(run)-len(use),train_each=train.shape[1],
        queries=len(test),overlap=int(contact[diag].sum()),opposite=int(contact[other].sum()),
        forced=int((hard[diag]!=0).sum()),reused_held_labels=0)


def prepare():
    for key in ['hidden','assessment','training']:verify(key)
    assert SEEDS==[47201,47202,47203]and EPOCHS==50 and BATCH==64
    for stage,ids in [('pilot',[1]),('held',PEOPLE)]:
        rows=[create(i)for i in ids]
        tab(661,stage,[dict(**pd.DataFrame(rows).sum().to_dict(),
               **digest([PLAN/f'p{i:02d}.npz'for i in ids]))])


def plan(i):
    with np.load(PLAN/f'p{i:02d}.npz')as z:return dict(z)


def verify_plan():
    q=pd.read_csv(ROOT/'results/S661/held.csv').iloc[0]
    assert digest([PLAN/f'p{i:02d}.npz'for i in PEOPLE])==q[['size','sha256','files']].to_dict()


def tensor(i):
    train=arrays(i,'training')
    parts=[]
    for j in np.unique(train['run']):
        a,b=signal(i,j,True)
        saved=train['x'][train['run']==j].reshape(len(b),128)
        # Float display and EEG resampler read unrounded digital values separately.
        np.testing.assert_allclose(b,saved,rtol=3.e-6,atol=5.e-5)
        parts.append(a)
    x=np.concatenate(parts)
    assert x.shape==(train['x'].shape[0]*M,len(SITES),103)
    return x,train['x'].reshape(len(x),128)


def scale(x,tr):
    mean=x[tr].mean((0,2),dtype=float)
    sd=x[tr].std((0,2),dtype=float)
    if not np.isfinite(mean+sd).all() or min(sd)<=0:raise ValueError('Invalid training signal')
    return mean.astype('f4')[:,None],sd.astype('f4')[:,None]


def setup():
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def fit(x,labels,query,seed):
    import torch
    from torch.nn.functional import cross_entropy
    torch.manual_seed(seed)
    model=network(8,103)
    X=torch.from_numpy(x)
    Y=torch.from_numpy(labels.astype('i8'))
    weight=torch.tensor([1.,5.5])
    optim=torch.optim.Adam(model.parameters(),lr=.001,eps=1.e-7,foreach=False)
    loss=[]
    for epoch in range(EPOCHS):
        model.train()
        order=torch.randperm(len(labels))
        acc=size=0.
        for start in range(0,len(labels),BATCH):
            j=order[start:start+BATCH]
            optim.zero_grad(set_to_none=True)
            value=cross_entropy(model(X[j]),Y[j],weight=weight)
            value.backward()
            optim.step();model.project()
            d=float(weight[Y[j]].sum())
            acc+=d*float(value.detach());size+=d
        loss.append(acc/size)
    if not np.isfinite(loss).all():raise ValueError('Nonfinite optimization')
    model.eval()
    with torch.inference_mode():
        v=torch.cat([model(u)for u in torch.from_numpy(query).split(128)])
        s=(v[:,1]-v[:,0]).numpy()
    return dict(score=s,loss=np.asarray(loss),**{'net_'+k:r.detach().numpy().copy()for k,r in model.state_dict().items()})


def train_user(i):
    t=time.monotonic()
    a=plan(i);y=a['labels'];q=a['test']
    x,u=tensor(i)
    folder=FITS/f'p{i:02d}'
    signature=hashlib.sha256(x.tobytes()).hexdigest()
    z=np.stack([margin(head(moments(u[tr],y)),u[q])for tr in a['train']])
    save(folder/'oas.npz',score=z,input_sha=signature)
    for j,tr in enumerate(a['train']):
        mean,sd=scale(x,tr)
        data=(x[tr]-mean)/sd;test=(x[q]-mean)/sd
        for seed in (SEEDS[:1]if i==1 else SEEDS):
            file=folder/f'bank{j}_{seed}.npz'
            if file.exists():
                with np.load(file)as z:
                    assert z['input_sha'].item()==signature and z['loss'].shape==(EPOCHS,)and z['score'].shape==(len(q),)
                continue
            r=fit(data,y,test,seed)
            save(file,input_sha=signature,mean=mean,sd=sd,**r)
            print(i,j,seed,'trained',int(time.monotonic()-t),flush=True)


def replay(i):
    import torch
    source=FITS/f'p{i:02d}'
    a=plan(i)
    x,u=tensor(i)
    sig=hashlib.sha256(x.tobytes()).hexdigest()
    errors=[];flips=0;items=0
    for b,tr in enumerate(a['train']):
        for seed in (SEEDS[:1]if i==1 else SEEDS):
            f=source/f'bank{b}_{seed}.npz'
            with np.load(f)as z:
                assert z['input_sha'].item()==sig
                mean,sd=scale(x,tr)
                np.testing.assert_array_equal(z['sd'],sd)
                np.testing.assert_array_equal(z['mean'],mean)
                model=network(8,103)
                model.load_state_dict({k[4:]:torch.tensor(z[k])for k in z if k.startswith('net_')},strict=True)
                model.eval()
                with torch.no_grad():
                    query=torch.tensor((x[a['test']]-z['mean'])/z['sd'])
                    val=np.concatenate([model(query[j:j+128]).numpy()for j in range(0,len(query),128)])
                delta=val[:,1]-val[:,0]
                np.testing.assert_array_equal(delta,z['score'])
                errors.append(float(np.max(abs(delta-z['score']))))
                flips+=int(np.sum((delta>0)!=(z['score']>0)));items+=len(delta)
        with np.load(source/'oas.npz')as z:
            np.testing.assert_allclose(z['score'][b],margin(head(moments(u[tr],a['labels'])),u[a['test']]),rtol=0,atol=2.e-10)
            assert z['input_sha'].item()==sig
    return dict(people=1,networks=len(errors),scores=items,max_abs=max(errors),flips=flips)


def seal():
    files=[p for i in PEOPLE for p in (FITS/f'p{i:02d}').glob('*.npz')]
    assert len(files)==17*7
    return digest(files)


if __name__=='__main__':
    op=sys.argv[1]
    if op=='plan':prepare()
    elif op=='pilot':
        setup();train_user(1);print(replay(1))
    elif op in ('fit','replay'):
        verify_plan();verify('training')
        with cf.ProcessPoolExecutor(int(sys.argv[2]),initializer=setup)as pool:
            if op=='fit':
                list(pool.map(train_user,PEOPLE))
                tab(661,'seal',[seal()])
            else:
                r=pd.DataFrame(pool.map(replay,PEOPLE))
                tab(661,'replay',[dict(people=r.people.sum(),networks=r.networks.sum(),
                    scores=r.scores.sum(),max_abs=r.max_abs.max(),flips=r.flips.sum())])
    else:raise ValueError('Unknown operation')
