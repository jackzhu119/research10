"""Recover a vertical entry affine from unsigned contact clocks.

The open-cell arrangement computes maximum simultaneous strict compatibility.
Touching equality-only faces have zero interior and are deliberately outside
the robustness claim. All computations use floating point.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog

@dataclass
class Strip:
    # lower, upper lines in (scale, mean), columns [intercept,slope]
    trial:int
    direction:int
    lower:np.ndarray
    upper:np.ndarray

def constraints(trial,raw_y,horizontal,cap=151):
    """Return feasible open branches for one trial. No attained target argument."""
    y=np.asarray(raw_y,float);x=np.asarray(horizontal,float)
    if y.ndim!=1 or not len(y) or y.shape!=x.shape or len(y)>cap or not np.isfinite(y+x).all():
        raise ValueError('Expected one finite active vector per coordinate')
    if max(abs(x))>=.30:return []
    t=np.arange(1,len(y)+1)
    mean=y.cumsum()/t
    width=(.42-np.sqrt(.05**2-np.maximum(0,abs(x)-.25)**2))*75/t
    lower=np.column_stack([mean,-width])
    upper=np.column_stack([mean,width])
    if len(y)==cap:return [Strip(trial,0,lower[:-1],upper[:-1])]
    return [Strip(trial,1,lower[:-1],np.vstack([upper[:-1],lower[-1]])),
            Strip(trial,-1,np.vstack([lower[:-1],upper[-1]]),upper[:-1])]

def envelope(lines,low=True):
    """Maximum of lower lines or minimum of upper lines for scale>0."""
    if not len(lines):return [(0.,np.inf,-np.inf if low else np.inf,0.)]
    factor=1 if low else -1
    hull=[]
    for k,m in sorted((factor*float(k),factor*float(m)) for m,k in lines):
        if hull and hull[-1][1]==k:
            if m<=hull[-1][2]:continue
            hull.pop()
        while hull:
            start,prev,c=hull[-1]
            at=(c-m)/(k-prev)
            if at>start:break
            hull.pop()
        hull.append((at if hull else -np.inf,k,m))
    return [(max(0.,a),b,factor*m,factor*k) for (a,k,m),(b,_,_) in
            zip(hull,hull[1:]+[(np.inf,0.,0.)]) if b>0]

def intervals(branch):
    low=envelope(branch.lower)
    high=envelope(branch.upper,False)
    i=j=0
    while i<len(low) and j<len(high):
        a,b,l,h=low[i];c,d,u,v=high[j]
        left=max(a,c);right=min(b,d)
        if h>v:right=min(right,(u-l)/(h-v))
        elif h<v:left=max(left,(u-l)/(h-v))
        elif l>=u:left=right
        if left<right:yield (left,right,l,h,u,v)
        i+=int(b<=d);j+=int(d<=b)

def breaks(tab):
    """All positive x-coordinates at which a pair of active boundaries can swap order."""
    out=list(tab[:,:2].ravel())
    pairs=np.vstack([tab[:,[0,1,2,3]],tab[:,[0,1,4,5]]])
    pairs=pairs[np.isfinite(pairs[:,2])]
    for i in range(0,len(pairs),256):
        x,y,c,k=pairs[i:i+256].T
        a,b,d,h=pairs.T
        with np.errstate(divide='ignore',invalid='ignore'):
            t=(c[:,None]-d)/(h-k[:,None])
        use=(t>np.maximum(x[:,None],a))&(t<np.minimum(y[:,None],b))
        out.extend(t[use])
    return np.unique(np.r_[0.,out,np.inf])

def bounds(branch):
    a,b=branch.lower,branch.upper
    mat=np.vstack([np.column_stack([-np.ones(len(a)),a[:,1]]),
                   np.column_stack([np.ones(len(b)),-b[:,1]])])
    rhs=np.r_[-a[:,0],b[:,0]]
    return mat,rhs

def center(subset):
    """Largest inscribed circle in common physical mean and scale units."""
    a,b=zip(*(bounds(q) for q in subset))
    mat=np.vstack([*a,[0.,-1.]])
    rhs=np.concatenate([*b,[0.]])
    aug=np.column_stack([mat,np.linalg.norm(mat,axis=1)])
    opt=linprog([0.,0.,-1.],A_ub=aug,b_ub=rhs,bounds=[(None,None),(0,None),(0,None)],method='highs')
    if opt.status==3:raise ValueError('Unbounded calibration region')
    if not opt.success:return
    mu,sd,r=opt.x
    if r>0 and np.all(mat@[mu,sd]<rhs):return mu,sd,r

def compatible(branch,mu,sd):
    mat,v=bounds(branch)
    return sd>0 and bool(np.all(mat@[mu,sd]<v))

def solve(branches):
    """Enumerate cells by interval sweeps. Disjoint branches represent alternate signs."""
    table=[(*row,k) for k,branch in enumerate(branches) for row in intervals(branch)]
    if not table:raise ValueError('No usable geometry')
    tab=np.array(table,float)
    cut=breaks(tab)
    active=set();count=0
    # Each open slab has fixed relative order for all its interval endpoints.
    for a,b in zip(cut[:-1],cut[1:]):
        x=a+(b-a)/2 if np.isfinite(b) else 2*a+1.
        if not a<x<b:continue
        live=tab[(tab[:,0]<x)&(x<tab[:,1])]
        lo=live[:,2]+x*live[:,3];hi=live[:,4]+x*live[:,5]
        good=lo<hi
        if not good.any():continue
        lo=lo[good];hi=hi[good];ids=live[good,-1].astype(int)
        v=np.r_[lo,hi];f=np.argsort(v)
        delta=np.where(f<len(lo),1,-1).cumsum()
        valid=v[f[:-1]]<v[f[1:]]
        for j in np.flatnonzero((delta[:-1]>=max(count,1))&valid):
            if delta[j]<count:continue
            q=tuple(sorted(ids[(lo<=v[f[j]])&(hi>=v[f[j+1]])].tolist()))
            if len(q)!=delta[j]:raise ArithmeticError('inconsistent interval order')
            if len(q)>count:active.clear();count=len(q)
            active.add(q)
    if not active:raise ValueError('No compatible region')
    centers=[]
    for q in sorted(active):
        sub=[branches[k] for k in q]
        assert len({w.trial for w in sub})==len(sub)
        sol=center(sub)
        if sol is not None:centers.append((*sol,q))
    if not centers:raise ArithmeticError('No stable open cell. Check for numerical degeneracy.')
    mu,sd,r,keys=max(centers,key=lambda z:z[2])
    mask=[i for i,b in enumerate(branches) if compatible(b,mu,sd)]
    assert tuple(mask)==keys and len(mask)==count
    return dict(mu=mu,sd=sd,radius=r,consensus=count,cells=len(centers),slabs=len(cut)-1)
