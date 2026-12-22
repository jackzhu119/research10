"""Forward recursion for a balanced side x speed design given only prior side readings.
All columns returned by forecast at j precede incorporating the j-th observation.
"""
import numpy as np
from choice_logit import tie_score

def channel(y,v):
    n=np.zeros((2,3))
    np.add.at(n,(y,v+1),1)
    return (n+.5)/(n.sum(1,keepdims=True)+1.5)
def margins(a,r):
    z=a.reshape(*a.shape[:-1],2,r)
    return z.sum(-1),z.sum(-2)

def filter_bank(observed,w,donors,r=3):
    """Returns a 6-way distribution, conditional on past observations and on
    each of the urn or dictionary models or their equal mixture.
    Uses one count dimension for the uniform contingency table, regardless of r.
    Log evidence ratio is kept finite via normalized messages except for genuine
    structural zeros of the library. No predictive floor."""
    n=len(observed);m=n//2;num=len(donors)
    if n%(2*r) or donors.shape[1]!=n or num==0:raise ValueError('bad shape')
    if np.any(np.sort(donors,axis=-1)!=np.repeat(np.arange(2*r),n//(2*r))):raise ValueError('bad support')
    if w.shape[0]!=2 or w.min()<0 or not np.allclose(w.sum(1),1):raise ValueError('channel')
    # urn[a] is probability of a right trials already consumed.
    urn=np.zeros(m+1);urn[0]=1.;lib=np.full(num,1/num)
    a=np.arange(m+1);side=donors//r
    ratio=0.;slot=np.eye(2*r)[donors].mean(0)
    currents=np.zeros((n,2*r));remaining=currents.copy()
    diagnostic=[]
    for i,o in enumerate(observed):
        rp=np.clip((m-a)/(n-i),0.,1.)
        right=rp*urn;left=(1-rp)*urn
        u=np.repeat([left.sum()/r,right.sum()/r],r)
        z=np.bincount(donors[:,i],weights=lib,minlength=2*r)
        norm=np.logaddexp(0.,ratio)
        mix=np.exp(ratio-norm);escape=np.exp(-norm)
        remaining[i]=u;currents[i]=u*escape+z*mix
        # disclosure only after prediction
        ur=left*w[0,o];ur[1:]+=right[:-1]*w[1,o]
        lp=lib*w[side[:,i],o]
        a0=ur.sum();b0=lp.sum()
        if a0<=0:raise ValueError('sensor incompatible with quota')
        obs=np.log(a0*escape+b0*mix)-np.log(a0)
        if b0>0:
            lr=ratio+np.log(b0/a0);lib=lp/b0
        else:
            lr=-np.inf;lib=lp
        exact=np.logaddexp(0.,lr)-np.logaddexp(0.,ratio)
        if abs(obs-exact)>1.e-10:raise ValueError('bad chain')
        diagnostic.append((mix,exact,lr,(lp>0).sum(),(margins(z,r)[1]>0).sum()))
        ratio=lr;urn=ur/a0
    diag=np.asarray(diagnostic)
    if abs(diag[:,1].sum()-(np.logaddexp(0.,ratio)-np.log(2)))>1.e-10:raise ValueError('evidence')
    if (np.abs(currents.sum(1)-1)>1.e-10).any() or (currents<0).any() or not np.isfinite(currents).all():raise ValueError('nonprobability')
    return currents,remaining,.5*slot+.5/(2*r),diag
def score(path,labels):
    v=path[np.arange(len(labels)),labels]
    if np.any(v<=0):raise ValueError('impossible under observed past')
    return tie_score(path,labels),np.log(v*path.shape[1])

def erase_pairing(donors,r=3):
    """Orbit of speed relabelings. Coarse channel posterior is invariant."""
    return np.concatenate([r*(donors//r)+(donors%r+j)%r for j in range(r)])
