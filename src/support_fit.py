"""S294b. Cross-fitted oriented filters from replicated categorical panels.

For independent sign donor i with response h, condition on scales
and an arbitrary direction w from other donors. Let C_i(w) be a
separated-view cubic moment. Under the common-response model
   E[h' (C_i(w) w) | w, scale] = a_i Pr_i(three distinct) (w'h)^4
where a_i>0. The donor can orient an inconsistent eigenvector
convention. Sum over i by linearity (not assuming leave-one-out terms
are independent). Training uses no target identity, probability or
anchor. Scale estimation, cross-view correlation and varying responses
can invalidate any empirical use of the conditional argument.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import scipy.linalg as la
from sklearn.covariance import oas
from panel_windows import SITES
from choice_support import centered

@dataclass(frozen=True)
class Panel:
    # Each response array is trial x item x repetition x feature
    X:tuple
    rows:tuple
    positions:tuple

def unroll(x,ids,cycles):
    k=ids.max()+1
    if k not in (12,36)or len(ids)!=cycles*k:raise ValueError('physical layout')
    p=ids.reshape(-1,k)
    assert (np.sort(p,axis=1)==np.arange(k)).all()
    a=np.argsort(p,axis=1)+k*np.arange(cycles)[:,None]
    z=x[a.T]
    return np.split(z,2 if k==12 else 1,axis=0)
def load(base,tag,view='post'):
    out={}
    paths=sorted((base/'s293features').glob(f'{tag}-*.npz'))
    for p in paths:
        q,person,run=p.stem.split('-')
        assert q==tag
        sub=out.setdefault(int(person),[])
        with np.load(p,allow_pickle=False)as a:
            assert list(a['channels'])==SITES
            assert not {'target','answer','y','code','symbol'}.intersection(a.files)
            for j,ids in enumerate(a['physical']):
                r=int(a['cycles'])
                x=a[view][j].astype(float)
                x=(x-x.mean(-1,keepdims=True)).reshape(len(x),-1)
                z=unroll(x,ids,r)
                t=unroll(a['ticks'][j]*1000./a['rate'],ids,r)
                sub.append(((q,int(person),int(run),j),z,t))
    return {s:Panel(tuple(np.stack(v)for v in zip(*(a[1]for a in obs),strict=True)),
                  tuple(a[0]for a in obs),tuple(np.stack(v)for v in zip(*(a[2]for a in obs),strict=True)))
            for s,obs in out.items()}
def remove(x,both=True):
    return centered(x)if both else x-x.mean(1,keepdims=True)

@lru_cache(None)
def index(n,order,gap=2,first=2):
    # First repeat defines scale only, next provides a temporal gap.
    return np.array([v for v in combinations(range(first,n),order)
        if min(np.diff(v))>=gap],int)
@dataclass
class Donor:
    panels:tuple
    second:np.ndarray
    cov:np.ndarray
    samples:int
    scale:float
    gap_ms:float

def prepare(item,both=True):
    raw=[remove(t,both)for t in item.X]
    scale=np.sqrt(np.mean([np.mean(z[:,:,0]**2)for z in raw]))
    if not np.isfinite(scale) or scale<=0:raise ValueError('cannot set scale')
    Z=[];U=[];R=[];gaps=[];total=0
    for y,t in zip(raw,item.positions,strict=True):
        x=y/scale
        n,k,r,p=x.shape
        if t.shape!=(n,k,r):raise ValueError('positions')
        ix=index(r,2)
        assert len(ix)and len(index(r,3))
        # Check intervals over all items jointly within physical views.
        gap0=t[:,:,2].min(1)-t[:,:,0].max(1)
        gap=t[:,:,ix[:,1]].min(1)-t[:,:,ix[:,0]].max(1)
        gaps.append(min(gap.min(),gap0.min()))
        a=x.reshape(n*k,r,p)
        m=np.zeros((r,r));m[ix[:,0],ix[:,1]]=1/(2*len(ix))
        m+=m.T.copy()
        v=(a.transpose(0,2,1)@(m@a)).sum(0)/n
        U.append(.5*(v+v.T))
        b=a[:,2:].reshape(-1,p)
        R.append(b.T@b/len(b));total+=len(b)
        Z.append(a)
    return Donor(tuple(Z),np.mean(U,axis=0),np.mean(R,axis=0),total,scale,min(gaps))

def covariance(donors):
    # OAS as in sklearn, via sufficient statistics of balanced donors.
    assert len(set(d.samples for d in donors))==1
    R=np.mean([d.cov for d in donors],axis=0)
    return oracle(R,sum(d.samples for d in donors))
def oracle(R,N):
    p=len(R);mu=np.trace(R)/p;alpha=(R*R).mean()
    den=(N+1.)*(alpha-mu*mu/p)
    shrink=min(1.,(alpha+mu*mu)/den)if den>0 else 1.
    return (1-shrink)*R+np.eye(p)*mu*shrink
def line(ds):
    G=np.mean([d.second for d in ds],axis=0)
    C=covariance(ds)
    lam,u=la.eigh(G,C)
    return u[:,-1],lam[-1],lam[-2]
def cubic(d,w):
    b=[]
    for X in d.panels:
        z=X@w
        i=index(z.shape[1],3)
        c=(z[:,i[:,0]]*z[:,i[:,1]]*z[:,i[:,2]]).mean()
        plug=(z[:,2:].mean(1)**3).mean()
        b.append((c,plug))
    return np.mean(b,axis=0)
def learn(ds,extra=True):
    ref,lam,nxt=line(ds)
    values=np.stack([cubic(d,ref)for d in ds])
    v=dict(same=ref*np.sign(values[:,0].sum()))
    basis=dict(same_eigen1=lam,same_eigen2=nxt)
    if len(ds)>1:
        W=[];Z=[];a=[]
        for i,d in enumerate(ds):
            w,l,h=line(ds[:i]+ds[i+1:])
            u,b=cubic(d,w)
            W.append(u*w);Z.append(b*w);a.append((u,b))
        v.update(cross=np.mean(W,axis=0),raw=np.mean(Z,axis=0))
        c=np.array(a)[:,0]
        basis.update(max_weight=np.max(abs(c))/np.abs(c).sum(),norm=np.linalg.norm(v['cross']))
    if extra:
        primary=v['cross']if 'cross'in v else v['same']
        v.update(negative=-primary,pre=primary,single=primary)
    return v,basis

GROUPS=('als','matrix','geo','guger','char')
def blind(base):
    dst=base/'s294fits';dst.mkdir(exist_ok=True)
    summary=[]
    for tag in GROUPS:
        x=load(base,tag)
        p={s:prepare(v)for s,v in x.items()}
        plain={s:prepare(v,False)for s,v in x.items()}
        gap=min(u.gap_ms for u in p.values())
        if gap<850:raise ValueError(('within-panel overlap',tag,gap))
        for test in sorted(p):
            others=[s for s in sorted(p)if s!=test]
            a,z=learn([p[s]for s in others])
            c,_=learn([plain[s]for s in others],False)
            a['uncentered']=c.get('cross',c['same'])
            u=np.zeros((7,len(SITES)))
            u[2:5,[SITES.index(s)for s in ('P3','Pz','P4')]]=1/9
            a['fixed']=u.ravel()
            np.savez_compressed(dst/f'{tag}-{test}.npz',**a)
            summary.append(dict(tag=tag,held=test,donors=len(others),scale=p[test].scale,
                gap_ms=p[test].gap_ms,**z))
    q=pd.DataFrame(summary)
    q.to_csv(dst/'blind.csv',index=False)
    print(q.groupby('tag').agg(held=('held','size'),min_gap=('gap_ms','min'),min_scale=('scale','min'),
             max_scale=('scale','max'),median_dominance=('max_weight','median'),max_dominance=('max_weight','max')).round(4))
if __name__=='__main__':blind(Path(sys.argv[1]))
