"""S435. Estimate common event response from a separate training recording.

No label vector is an input to kernel estimation or overlap computation.
In the direct verification each impulse (including the one being evaluated)
uses the same kernel.
"""
import io,zipfile,sys,re
import numpy as np
import pandas as pd
from scipy.io import loadmat
from marker_views import SOURCE,HOME,names,schedule
from first_order import BASE,tab
from rotation_decomposition import save

DEST=BASE/'s435features'
FS=128
EDGES=np.rint(np.arange(-4,13)*FS/20).astype(int)


def signals(X,t):
    w=np.stack([X[t[:,None]+np.arange(a,b)].mean(1)for a,b in zip(EDGES,EDGES[1:])],axis=1)
    z=w[:,4:]-w[:,:4].mean(1,keepdims=True)
    return z-z.mean(2,keepdims=True)


def unit(z):
    d=np.sqrt(np.mean(z*z,axis=(-2,-1),keepdims=True))
    return np.divide(z,d,out=np.zeros_like(z),where=d>0)


def basis():
    K=np.zeros((int(EDGES[-1]),12))
    for i,(a,b)in enumerate(zip(EDGES[4:],EDGES[5:])):K[a:b,i]=1.
    assert np.all(K.sum(1)==1)
    return K


def design(n,t):
    """A boxcar response on the actual 128 Hz grid plus an intercept."""
    X=np.zeros((n,12))
    K=basis()
    for q in t:
        size=min(n-q,len(K))
        X[q:q+size]+=K[:size]
    return np.column_stack([np.ones(n),X])


def learn(eeg,t):
    X=design(len(eeg),t)
    y=eeg-eeg.mean(1,keepdims=True)
    b,_,rank,d=np.linalg.lstsq(X,y,rcond=None)
    if rank!=13:raise ValueError('non-identifiable response')
    h=basis()@b[1:]
    amount=np.sum((y-y.mean(0))**2)
    loss=1-np.sum((X@b-y)**2)/amount if amount else np.nan
    return h,dict(condition=d[0]/d[-1],unlabeled_R2=loss,train_events=len(t))


def overlap(n,t,selected,h):
    """Direct contributions from strictly earlier and later recorded impulses."""
    left=-EDGES[0]
    L=len(h)
    bank=np.zeros((2,L+left,L+left,h.shape[1]))
    bins=np.arange(-left,L)
    # Cache by signed onset difference. For each event time v, measure
    # response h[k-v] at time k in the current event's measurement window.
    for i in range(1,L+left):
        for side,lag in enumerate((-i,i)):
            q=bins-lag
            known=(q>=0)&(q<L)
            bank[side,i,known]=h[q[known]]
    kernel=bank.reshape(-1,L+left,h.shape[1])
    p=np.stack([kernel[:,a+left:b+left].mean(1) for a,b in zip(EDGES,EDGES[1:])],axis=1)
    p=p[:,4:]-p[:,:4].mean(1,keepdims=True)
    p=p-p.mean(2,keepdims=True)
    p=p.reshape(2,L+left,12,-1)
    out=np.zeros((2,len(selected),12,h.shape[1]))
    for i,u in enumerate(selected):
        prev=t[np.searchsorted(t,u-L-left+1):np.searchsorted(t,u)]
        nxt=t[np.searchsorted(t,u+1):np.searchsorted(t,u+L)]
        out[0,i]=p[0,u-prev].sum(0)
        out[1,i]=p[1,nxt-u].sum(0)
    blind=np.zeros((n,h.shape[1]))
    for tick in t:
        take=min(n-tick,L)
        blind[tick:tick+take]+=h[:take]
    own=np.zeros((L+left,h.shape[1]))
    own[left:]=h
    SELF=signals(own,np.array([left]))
    all_events=signals(blind,selected)
    err=np.max(abs(all_events-out.sum(0)-SELF))/max(np.max(abs(all_events)),1.e-12)
    assert err<1.e-10
    return out,SELF[0],err


def check():
    rng=np.random.default_rng(435)
    q=[]
    for count in (1,8,17):
        n=5000;t=np.r_[120,rng.integers(18,100,80).cumsum()+120]
        t=t[t<n-EDGES[-1]]
        B=rng.normal(size=(13,count));eeg=design(n,t)@B
        h,s=learn(eeg,t)
        want=basis()@(B[1:]-B[1:].mean(1,keepdims=True))
        err=np.max(abs(h-want))
        _,_,a=overlap(n,t,t,h)
        assert err<1e-10
        q.append(dict(channels=count,response_error=err,superposition_error=a))
    tab(435,'algebra',q)


def extract(j):
    path=DEST/('%02d'%j)
    path.mkdir(exist_ok=True,parents=True)
    rows=[]
    meta=HOME/'bi2012'/('%02d'%j)
    R=pd.read_csv(meta/'recordings.csv')
    for file in sorted((SOURCE/'bi2012'/('%02d'%j)).glob('*.zip')):
        person=int(re.search(r'subject_(\d+)',file.name)[1])
        with zipfile.ZipFile(file)as p:
            phases=dict((a,n)for n,a in names('bi2012',p))
            tr=loadmat(io.BytesIO(p.read(phases['training'])))['training']
            te=loadmat(io.BytesIO(p.read(phases['online'])))['online']
        assert tr.shape[1]==te.shape[1]==20
        h,stats=learn(tr[:,1:18].astype(float),np.flatnonzero(tr[:,18]==1))
        info=R[(R.phase=='online')&(R.person==person)].iloc[0]
        t,jr,ids,a=schedule('bi2012',te[:,18].astype(int),FS)
        with np.load(meta/(info.key+'.npz'))as b:
            ords=b['ordinal']
            ticks=t[jr[ords]]
            np.testing.assert_allclose(np.diff(ticks),b['gaps']*FS)
            eeg=te[:,1:18].astype(float)
            real=signals(eeg,ticks.ravel())
            Z=unit(real).reshape(len(ords),12,-1).astype(np.float32)
            err=np.max(abs(Z-b['post']))
            assert err<2e-6
        both,self0,parity=overlap(len(te),t,ticks.ravel(),h)
        test_count=len(ords)
        size=np.sqrt(np.mean((tr[:,1:18]-tr[:,1:18].mean(1,keepdims=True))**2))
        assert size>0
        def aligned(x):return x.reshape(test_count,12,12,17)
        save(path/(info.key+'.npz'),Y=aligned(real),earlier=aligned(both[0]),later=aligned(both[1]),
             template=self0,train_scale=size,kernel=h)
        flat=np.ptp(te[:,1:18],axis=0)==0
        raw_t=te[:,0]
        rows.append(dict(person=person,source=info.key,n=test_count,parity=parity,feature_error=err,
                    time_error_ms=1000*np.max(abs(np.diff(raw_t[ticks],axis=1)-np.diff(ticks,axis=1)/FS)),
                    nonmonotone=np.sum(np.diff(raw_t)<=0),recorded=len(raw_t),
                    **{'flat_input_%02d'%(i+1):int(v)for i,v in enumerate(flat)},**stats))
    assert len(rows)==len(R[R.phase=='online'])>0
    pd.DataFrame(rows).to_csv(path/'verified.csv',index=False)
    print(j,len(rows),sum(r['n']for r in rows),flush=True)


if __name__=='__main__':
    for i in sys.argv[1:]:
        if i=='check':check()
        else:extract(int(i))
