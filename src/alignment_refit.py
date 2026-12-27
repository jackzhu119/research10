"""S474. Full refitting of all S466 clock-dependent steps in each alignment draw.

Use the same subject shifts for the paired PC and VR observations. The real
EEG, targets, routing, folds and supervised xDAWN inputs are never permuted.
"""
from types import SimpleNamespace
from pathlib import Path
import sys,time
import numpy as np
import pandas as pd
from first_order import BASE,tab
from display_augmentation import (intervals,pairwise,combine,OUT as S466)
from command_traces import load,HOME
from appliance_eeg import hit,fit_logit,bits
from marker_inference import adjust
from rotation_decomposition import save

OUT=BASE/'s474out'
COUNT=9999
MODELS=['joint12','joint_hidden']
DEVS=['PC','VR']

def roll_index(shift,n=12):
    v=np.asarray(shift)
    if v.ndim!=1 or v.dtype.kind not in 'iu' or np.any(v>=n) or np.any(v<0):
        raise ValueError('invalid per-person rotation')
    return (n*np.arange(len(v))[:,None]+(np.arange(n)[None,:]+v[:,None])%n).ravel()

def encode(x,mask):
    """Category zero contributes nothing. Other categories never use test labels."""
    a=np.zeros_like(x,dtype=int)
    _,k=np.unique(x[mask],return_inverse=True)
    a[mask]=k+1
    return a

def lookup(code,labels,h):
    """All outer-by-inner tables. Drop both held folds, or only one on diagonal.

    Codes absent in a training set share the single unknown bin of S466, even
    if their values occur as distinct levels in a held set.
    """
    n=int(code.max())+1
    w=code+n*h[:,None]
    def counts(v):
        s=np.bincount(v.ravel(),minlength=5*n).reshape(5,-1)
        train=s.sum(0)[None,None,:]-s[:,None,:]-s[None,:,:]
        train[np.arange(5),np.arange(5)]+=s
        train[:,:,0]=0
        return train
    pos=counts(w[labels])
    neg=counts(w[~labels])
    levels=((pos+neg)>0).sum(2,keepdims=True)+1
    p=(pos+1)/(pos.sum(2,keepdims=True)+levels)
    q=(neg+1)/(neg.sum(2,keepdims=True)+levels)
    b=np.log(p/q)
    b[:,:,0]=0
    return b[:,h[:,None],code]

def setup(dev):
    a=load(dev)
    assert a.C.shape==(240,3,60,2)
    h=a.fold
    assert np.all(h==np.repeat(np.arange(20)%5,12))
    assert np.array_equal(a.people,np.repeat(np.unique(a.people),12))
    D,terminal=intervals(a,dev)
    p=np.random.default_rng([462,1 if dev=='PC'else 2]).random(D.shape).argsort(1)
    inv=p.argsort(1)
    def restore(z):return np.take_along_axis(z,inv,axis=1)
    np.testing.assert_array_equal(terminal,p%12==11)
    # Undo the simulator's harmless order scrambling only for mapping donor
    # clocks onto recipient slots. No physical timing is exposed to the ERP.
    W=np.stack([encode(D,~terminal),encode(D,terminal),a.C[:,0,:,0],
                encode(a.C[:,0,:,1],np.ones_like(D,bool))])
    raw=np.take_along_axis(W,inv[None],axis=2)
    np.testing.assert_array_equal(W,np.take_along_axis(raw,p[None],axis=2))
    with np.load(HOME/(dev+'.npz'))as f:code=f['code']
    R=((code[:,:,None]==np.arange(36)//6)|(code[:,:,None]==6+np.arange(36)%6))
    np.testing.assert_array_equal(R,a.membership)
    np.testing.assert_array_equal(np.sort(code),np.tile(np.repeat(np.arange(12),5),(240,1)))
    with np.load(S466/(dev+'_nested.npz'))as f:e=f['E']
    eeg=np.stack([pairwise(v)for v in e])
    with np.load(S466/(dev+'.npz'))as f:
        check={k:f[k]for k in MODELS+['svm']}
        np.testing.assert_array_equal(f['y'],a.y)
        np.testing.assert_array_equal(f['fold'],h)
        np.testing.assert_array_equal(f['person'],a.people)
    np.testing.assert_allclose(eeg[h,np.arange(len(h))],check['svm'])
    return SimpleNamespace(a=a,h=h,dev=dev,p=p,inv=inv,eeg=eeg,E=e,D=D,terminal=terminal,
                    raw=raw,sort=code.argsort(1),check=check,real=hit(check['svm'],a.y))

def pool(event,sort):
    """Each routing ID occurs five times. Sum first within ID, then across axes."""
    v=np.take_along_axis(event,sort[None],axis=2).reshape(-1,len(sort),12,5).sum(-1)
    q=(v[:,:,:6,None]+v[:,:,None,6:]).reshape(len(v),len(sort),36)
    return q-q.mean(2,keepdims=True)

def fast(s,shift):
    a=s.a
    idx=roll_index(shift)
    U=np.take_along_axis(s.raw[:,idx],s.p[None],axis=2)
    fields=[pool(lookup(U[j],a.Y,s.h),s.sort)for j in (0,1,3)]
    root=pool(U[2:3].astype(float),s.sort)
    z=[fields[0],fields[1],np.broadcast_to(root,fields[0].shape),fields[2],s.eeg]
    pred=np.empty((2,240,36))
    coefs=np.empty((2,5,3))
    for k in range(5):
        tr=s.h!=k;te=~tr
        x=np.stack([t[k]for t in z],axis=2)
        scale=np.sqrt((x[tr]**2).mean((0,1)))
        scale[scale==0]=1.
        x/=scale
        for m,cols in enumerate(([0,1,4],[2,3,4])):
            w=fit_logit(x[tr][:,:,cols],a.y[tr])
            coefs[m,k]=w
            pred[m,te]=x[te][:,:,cols]@w
    if not np.isfinite(pred).all():raise ValueError('nonfinite scores')
    return pred,coefs

def reference(s,shift):
    # Use slow and literal S466 implementation. Reconstruct the 60-event order
    # separately for each subject and map one complete clock at a time.
    a=SimpleNamespace(**vars(s.a));a.C=a.C.copy()
    d=s.D.copy()
    for j,p in enumerate(np.unique(a.people)):
        rows=np.flatnonzero(a.people==p)
        for i,t in zip(rows,np.roll(rows,-int(shift[j]))):
            donors=np.array([np.flatnonzero(s.p[t]==slot)[0]for slot in s.p[i]])
            d[i]=s.D[t,donors]
            np.testing.assert_array_equal(s.terminal[i],s.terminal[t,donors])
            a.C[i]=s.a.C[t][:,donors]
    ref=np.full((2,240,36),np.nan)
    for k in range(5):
        scores,_=combine(a,k,s.E[k],d,s.terminal)
        for j,name in enumerate(MODELS):ref[j,s.h==k]=scores[name]
    return ref

def verify():
    out=[]
    for dev in DEVS:
        s=setup(dev)
        for case,v in [('original',np.zeros(20,int)),('one',np.ones(20,int)),('mixed',np.arange(20)%12)]:
            pred,_=fast(s,v)
            ref=reference(s,v)
            for j,name in enumerate(MODELS):
                if case=='original':np.testing.assert_allclose(ref[j],s.check[name],atol=1.e-8,rtol=0)
                np.testing.assert_allclose(pred[j],ref[j],atol=1.e-5,rtol=0)
                q=lambda x:x>=x.max(1,keepdims=True)-1.e-10
                np.testing.assert_array_equal(q(pred[j]),q(ref[j]))
                out.append(dict(device=dev,model=name,case=case,rows=len(pred[j]),
                    max_abs_error=np.max(abs(pred[j]-ref[j])),changed=0))
    tab(474,'parity',out)
    print('exact top sets',sum(r['rows']for r in out),'max error',max(r['max_abs_error']for r in out))

def shifts():
    return np.vstack([np.zeros((1,20),int),np.random.default_rng(474).integers(0,12,(COUNT,20))])

def compute(limit=COUNT+1,batch=100):
    if not 1<=limit<=COUNT+1 or limit%batch:raise ValueError('complete batches required')
    W=shifts()
    devs=[setup(k)for k in DEVS]
    np.testing.assert_array_equal(devs[0].h,devs[1].h)
    np.testing.assert_array_equal([p[-2:]for p in devs[0].a.people],[p[-2:]for p in devs[1].a.people])
    t=time.monotonic()
    for i in range(0,limit,batch):
        path=OUT/('%05d.npz'%i)
        if path.exists():
            with np.load(path)as a:
                np.testing.assert_array_equal(a['shifts'],W[i:i+batch])
                assert a['hits'].shape==(batch,2,2,240)
            continue
        stats=[];loss=[];weights=[]
        for v in W[i:i+batch]:
            H=[];L=[];C=[]
            for s in devs:
                P,c=fast(s,v)
                H.append(np.stack([hit(p,s.a.y)for p in P]))
                L.append(np.stack([bits(p,s.a.y)for p in P]))
                C.append(c)
            stats.append(H);loss.append(L);weights.append(C)
        save(path,shifts=W[i:i+batch],hits=np.array(stats),loss=np.array(loss),coefs=np.array(weights))
        print('completed draws incl. observed',i+batch,'elapsed',round(time.monotonic()-t,2),flush=True)

def report():
    paths=sorted(OUT.glob('?????.npz'))
    assert len(paths)*100==COUNT+1
    H=[];L=[];V=[]
    for path in paths:
        with np.load(path,allow_pickle=False)as f:
            H.append(f['hits']);L.append(f['loss']);V.append(f['shifts'])
            assert np.isfinite(f['coefs']).all()
    np.testing.assert_array_equal(np.concatenate(V),shifts())
    Q=np.concatenate(H)
    losses=np.concatenate(L).mean(3)
    assert Q.shape==(COUNT+1,2,2,240)and np.isfinite(Q).all() and np.isfinite(losses).all()
    out=[];extra=[]
    for i,key in enumerate(DEVS):
        s=setup(key)
        for j,name in enumerate(MODELS):
            np.testing.assert_array_equal(Q[0,i,j],hit(s.check[name],s.a.y))
            q=Q[:,i,j].mean(1)-s.real.mean()
            n=int((q[1:]>=q[0]-1.e-12).sum())
            x=q[1:];lo,med,hi=np.quantile(x,[.025,.5,.975])
            row=dict(device=key,head=name,people=20,decisions=240,rotations=COUNT,base=s.real.mean(),
                   joint=Q[0,i,j].mean(),gain=q[0],rotated_mean=x.mean(),rotated025=lo,rotated50=med,
                   rotated975=hi,rotated_max=x.max(),ge=n,p=(1+n)/(1+COUNT))
            out.append(row)
            extra.append(dict(device=key,head=name,aligned_bits=losses[0,i,j],
                   rotated_bits=losses[1:,i,j].mean(),draws=COUNT,outer_fits=(COUNT+1)*5,
                   all_outputs_finite=True))
    for r,p in zip(out,adjust([x['p']for x in out])):r['holm']=p
    tab(474,'primary',out);tab(474,'diagnostics',extra)
    print(pd.DataFrame(out).round(6).to_string(index=False))

if __name__=='__main__':
    if sys.argv[1]=='verify':verify()
    elif sys.argv[1]=='run':compute()
    elif sys.argv[1]=='report':report()
    else:raise ValueError('expected verify, run or report')
