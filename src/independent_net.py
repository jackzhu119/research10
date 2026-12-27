"""S472. Fixed EEGNet-8,2 analog, applied to each averaged candidate separately.
Only this module requires torch==2.7.1 (CPU). All training tensors stay private.
"""
from pathlib import Path
import gc,sys,time
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from first_order import BASE,tab,LCD
from display_conventional import common,examples,DEVS
from command_traces import HOME
from cyclic_check import evaluate
from appliance_eeg import interval,idx
from marker_inference import adjust
from composition_scores import sign_test
from five_codes import votes
from rotation_decomposition import save
from bci_audit import top

SOURCE=BASE/'s472views'
OUT=BASE/'s472out'
TAGS=['LCD','BS','PC','VR']
ARMS=['real','clock','disjoint']
SEEDS=[47201,47202,47203]
EPOCHS=50
BATCH=64

def permutation(tag):
    # Older extractions used lexical *source file* order; S400 uses
    # normalized numeric stream order. Join by unique keys, not array row.
    from held_appliance import pool
    frames,p,y,f=pool(tag)
    keys=np.array([str(q.stream)+'-'+str(q.number)for q in frames])
    source=[]
    for label in LCD if tag=='LCD'else ['BS']:
        with np.load(HOME/(label+'.npz'))as a:source.extend(a['key'].tolist())
    if not (set(keys)==set(source)and len(keys)==len(set(keys))==len(source)):
        raise ValueError('incomplete join')
    q={v:i for i,v in enumerate(source)}
    J=np.array([q[v]for v in keys])
    with np.load(BASE/'s462out'/(tag+'.npz'))as a:
        np.testing.assert_array_equal(y,a['y'][J])
        np.testing.assert_array_equal(f,a['fold'][J])
        for name in set(p):assert len(set(a['person'][J][p==name]))==1
    return J

def chronological():
    rows=[];summary=[]
    from command_traces import TAGS as tasks
    for tag in tasks:
        with np.load(BASE/'s462out'/(tag+'.npz'))as ref:
            J=permutation(tag)if tag in TAGS[:2]else np.arange(len(ref['y']))
            pred=top(ref['schedule_real'][J])
            r,s=evaluate(pred,ref['y'][J],ref['person'][J],ref['fold'][J],tag,'schedule_real')
            rows+=r;summary.append(dict(**s,numeric_order_moves=(J!=np.arange(len(J))).sum()))
    for r,p in zip(summary,adjust([v['replicated']for v in summary])):r['holm']=p
    tab(464,'numeric_order',summary);tab(464,'numeric_order_folds',rows)
    print(pd.DataFrame(summary).round(6).to_string(index=False),flush=True)

def down(X,fs):
    Z=np.empty((*X.shape[:-1],103),np.float32)
    for j in range(0,len(Z),48):
        Z[j:j+48]=resample_poly(X[j:j+48],128,fs,axis=-1)
    assert np.isfinite(Z).all()
    return Z

def prep(tag):
    path=SOURCE/(tag+'.npz')
    if path.is_file():return
    if tag in DEVS:
        a=common(tag)
        x,_,_=examples(a,ARMS)
        V={m:down(x[m].reshape(-1,*x[m].shape[2:]),512)for m in ARMS}
        y=a.y;p=a.people;f=a.fold;lab=a.label
    else:
        from held_appliance import data,pool
        permutation(tag)
        _,p,y,f=pool(tag)
        V={}
        for arm in ARMS:
            X,z,people,folds,k=data(tag,arm)
            np.testing.assert_array_equal(people,p);np.testing.assert_array_equal(folds,f)
            lab=z.reshape(-1,k).astype(bool)
            np.testing.assert_array_equal(lab.argmax(1),y)
            V[arm]=down(X,500)
            del X
    assert all(len(z)==lab.size and np.isfinite(z).all()for z in V.values())
    save(path,y=y,person=p,fold=f,label=lab,**V)
    print('prepared',tag,V['real'].shape,len(set(p)),flush=True)

def network(channels,T=103):
    import torch
    from torch import nn
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            def norm(c):return nn.BatchNorm2d(c,eps=1e-3,momentum=.01)
            self.spatial=nn.Conv2d(8,16,(channels,1),groups=8,bias=False)
            self.features=nn.Sequential(nn.ZeroPad2d((31,32,0,0)),nn.Conv2d(1,8,(1,64),bias=False),norm(8),
                 self.spatial,norm(16),nn.ELU(),nn.AvgPool2d((1,4)),nn.Dropout(.5),
                 nn.ZeroPad2d((7,8,0,0)),nn.Conv2d(16,16,(1,16),groups=16,bias=False),
                 nn.Conv2d(16,16,1,bias=False),norm(16),nn.ELU(),nn.AvgPool2d((1,8)),nn.Dropout(.5))
            self.end=nn.Linear(16*(T//32),2)
            for r in self.modules():
                if isinstance(r,(nn.Conv2d,nn.Linear)):
                    nn.init.xavier_uniform_(r.weight)
                    if r.bias is not None:nn.init.zeros_(r.bias)
        def forward(self,x):return self.end(self.features(x[:,None]).flatten(1))
        def project(self):
            with torch.no_grad():
                for layer,cap in ((self.spatial,1.),(self.end,.25)):
                    w=layer.weight
                    s=w.flatten(1).norm(2,dim=1).clamp_min(cap)
                    w.mul_((cap/s).view(-1,*([1]*(w.ndim-1))))
    return Net().to(memory_format=torch.channels_last)

def state_path(tag,seed,h,arm):return OUT/tag/('%d_%d_%s.npz'%(seed,h,arm))

def train(tag,V,seed,h,arm,extra=None):
    import torch
    from torch.nn.functional import cross_entropy
    dest=state_path(tag,seed,h,arm)
    root=OUT
    if extra is not None:
        # S475 reuses only the registered real-input training implementation.
        if not 0<=h<extra<5 or arm!='real':raise ValueError('ordered distinct held folds, real arm only')
        root=BASE/'s475out'
        dest=root/tag/('%d_%d%d.npz'%(seed,h,extra))
    if dest.is_file():return
    t0=time.monotonic()
    torch.manual_seed(seed+1000*h+10000*TAGS.index(tag))
    p=V['person'];f=V['fold'];label=V['label']
    test=f==h;k=label.shape[1]
    if extra is not None:test|=f==extra
    if set(p[test])&set(p[~test]):raise ValueError('participant crossed split')
    use=np.repeat(test,k)
    X=torch.from_numpy(V[arm][~use])
    Y=torch.from_numpy(label.ravel()[~use].astype('int64'))
    assert np.all(label.sum(1)==(2 if tag in DEVS else 1))
    w=torch.tensor([1.,5. if tag in DEVS else k-1.])
    model=network(X.shape[1])
    opt=torch.optim.Adam(model.parameters(),lr=.001,eps=1e-7,foreach=False)
    loss=[]
    for _ in range(EPOCHS):
        model.train()
        order=torch.randperm(len(X))
        running=0.;count=0.
        for b in range(0,len(order),BATCH):
            j=order[b:b+BATCH]
            opt.zero_grad(set_to_none=True)
            pred=model(X[j])
            value=cross_entropy(pred,Y[j],weight=w)
            value.backward();opt.step();model.project()
            total=float(w[Y[j]].sum())
            running+=total*float(value.detach());count+=total
        loss.append(running/count)
    if not np.isfinite(loss).all():raise FloatingPointError('training loss')
    def apply(x):
        model.eval()
        with torch.inference_mode():
            q=torch.from_numpy(x)
            p=torch.cat([model(q[j:j+128])for j in range(0,len(q),128)]).numpy()
        return (p[:,1]-p[:,0]).reshape(-1,k)
    evaluate_arms=ARMS if arm=='real'and extra is None else [arm]
    logits={m:apply(V[m][use])for m in evaluate_arms}
    assert all(np.isfinite(x).all()for x in logits.values())
    pars={name:x.numpy() for name,x in model.state_dict().items()}
    save(root/'models'/tag/dest.name,**pars)
    save(dest,holdout=np.flatnonzero(test),loss=np.array(loss),**logits)
    print('fit',tag,seed,h if extra is None else (h,extra),arm,'seconds',round(time.monotonic()-t0,2),flush=True)

def run(tag,seed,folds=range(5)):
    import torch
    if seed not in SEEDS or tag not in TAGS:raise ValueError('unregistered fit')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(SOURCE/(tag+'.npz'))as a:V=dict(a)
    for h in folds:
        for arm in ARMS:train(tag,V,seed,h,arm)

def report():
    rows=[];eff=[];each=[];cyc=[];qc=[]
    for tag in TAGS:
        with np.load(SOURCE/(tag+'.npz'))as a:
            p=a['person'];y=a['y'];f=a['fold'];k=a['label'].shape[1]
        def decide(s):return votes(s)if tag in DEVS else top(s)
        U={}
        for seed in SEEDS:
            pred={}
            for h in range(5):
                for arm in ARMS:
                    with np.load(state_path(tag,seed,h,arm))as b:
                        j=b['holdout']
                        np.testing.assert_array_equal(j,np.flatnonzero(f==h))
                        curve=b['loss']
                        assert len(curve)==EPOCHS
                        qc.append(dict(tag=tag,seed=seed,fold=h,train=arm,n=len(j),train_n=len(y)-len(j),
                            held_people=len(set(p[j])),first_loss=curve[0],last_loss=curve[-1]))
                        for ev in ARMS if arm=='real'else [arm]:
                            name=arm if ev==arm else arm+'_to_'+ev
                            pred.setdefault(name,np.full((len(p),k),np.nan))[j]=b[ev]
            for name,q in pred.items():
                assert np.isfinite(q).all()
                U.setdefault(name,[]).append(q)
                v=decide(q)[np.arange(len(y)),y]
                each.append(dict(tag=tag,seed=seed,method=name,estimate=pd.Series(v).groupby(p).mean().mean()))
        P={name:decide(np.mean(Q,axis=0))for name,Q in U.items()}
        A=pd.DataFrame({m:v[np.arange(len(y)),y]for m,v in P.items()})
        B=A.groupby(p).mean()
        strata=[s[:2]for s in B.index]if tag=='LCD'else [0]*len(B)
        I=idx(tag,strata,seed=472)
        meta=dict(tag=tag,people=len(B),n=len(y),k=next(iter(P.values())).shape[1])
        for key,v in B.items():
            rows.append(dict(**meta,arm=key,hits=A[key].sum(),ties=(P[key].max(1)<1).sum(),
                             **interval(v.to_numpy(),I)))
            if key!='real':
                _,s=evaluate(P[key],y,p,f,tag,key)
                cyc.append(s)
        for l,r in [('clock','disjoint'),('real_to_clock','real_to_disjoint')]:
            x=(B[l]-B[r]).to_numpy();pos,neg,pv=sign_test(x)
            eff.append(dict(**meta,left=l,right=r,pos=pos,neg=neg,p=pv,**interval(x,I)))
    assert len(eff)==8
    for a in (eff,cyc):
        for r,v in zip(a,adjust([row.get('p',row.get('replicated'))for row in a])):r['holm']=v
    for key,data in [('accuracy',rows),('primary',eff),('seeds',each),('training',qc),('cyclic',cyc)]:tab(472,key,data)
    print(pd.DataFrame(rows).pivot(index='tag',columns='arm',values='estimate').round(5).to_string())
    print(pd.DataFrame(eff).round(5).to_string(index=False))

if __name__=='__main__':
    kind=sys.argv[1]
    if kind=='prepare':
        chronological()
        for g in TAGS:prep(g);gc.collect()
    elif kind=='report':report()
    elif kind=='train':
        run(sys.argv[2],int(sys.argv[3]),range(5)if len(sys.argv)==4 else list(map(int,sys.argv[4:])))
    else:raise ValueError('prepare or train TAG SEED [FOLD ...] or report')
