"""S112. Restore orientation ambiguity explicitly. No cue labels for prediction."""
from itertools import permutations,product
from functools import lru_cache
import numpy as np
from order_unknown import enumerate_clocks

@lru_cache(maxsize=4)
def symmetry(route,size=24):
    if route not in ('H','HH','HV'):raise ValueError('Bad route')
    v=0 if route=='H' else 1 if route=='HV' else size//4
    flip=[]
    for row in product((False,True),repeat=1+v):
        h=np.array([row[0]]*size)
        y=np.array([False]*size) if v==0 else np.repeat(row[1:],size//v)
        flip.append(np.stack([h,y],axis=1))
    return np.stack(flip)

def restore(orders,route):
    o=np.asarray(orders,dtype=np.int8)
    if o.ndim!=2 or not o.shape[1] or o.shape[1]%(2*len(route)):raise ValueError('Require complete packets')
    if not len(o):return o
    c=(o-1)//2
    flips=symmetry(route,o.shape[1])
    z=flips[:,np.arange(o.shape[1]),c]
    return (((o[None]-1)^z.astype('i1'))+1).reshape(-1,o.shape[1])

def feasible(clock):
    rows=[s[keep] for _,s,keep in enumerate_clocks(clock) if s is not None and keep.any()]
    if not rows:return np.empty((0,24),np.int8)
    return restore(np.vstack(rows),clock.route)

def score(x,omit=None):
    v=np.asarray(x,float)
    n,d=v.shape
    if d not in (1,2) or not np.isfinite(v).all():raise ValueError('Bad EEG score input')
    mask=np.ones(n,bool)
    if omit is not None:mask[omit]=False
    z=np.zeros_like(v)
    a=v[mask];sd=a.std(0)
    z[mask]=np.divide(a-a.mean(0),sd,where=sd>0,out=np.zeros_like(a))
    return np.stack([z,-z],2).reshape(n,2*d)

def maximum(points,pool):
    """Uniform marginal votes over all maximizing orders."""
    n,d=points.shape
    if not len(pool):raise ValueError('Empty pool')
    val=points[np.arange(n),pool-1].sum(1)
    good=pool[val==val.max()]
    if len(good)==1:return np.eye(d)[good[0]-1]
    return np.column_stack([(good==i).mean(0) for i in range(1,d+1)])

@lru_cache(maxsize=2)
def choices(d):return np.array(list(permutations(range(1,d+1))),np.int8)

def schedule(s):
    n,d=s.shape
    return np.concatenate([maximum(s[i:i+d],choices(d)) for i in range(0,n,d)])
def independent(s):
    hit=(s==s.max(1,keepdims=True))
    return hit/hit.sum(1,keepdims=True)

def infer(B,D,clock,rng):
    physical=feasible(clock)
    n,d=24,2*clock.dim
    assert B.shape==D.shape==(n,clock.dim) and physical.shape[1]==n
    supported=len(physical)>0
    results={}
    for name,input in [('D',D),('B',B),('permuted',D[rng.permutation(n)])]:
        points=score(input)
        q=schedule(points)
        results[name+'_alone']=independent(points)
        results[name+'_schedule']=q
        results[name+'_joint']=maximum(points,physical) if supported else q
    uniform=np.full((n,d),1./d)
    if not supported:
        results['no_scores']=results['D_held']=uniform
    else:
        results['no_scores']=maximum(np.zeros((n,d)),physical)
        # Pure timing must preserve global polarity, regardless of the actual order.
        np.testing.assert_array_equal(results['no_scores'][:,::2],results['no_scores'][:,1::2])
        held=[]
        for i in range(0,n,d):
            omitted=slice(i,i+d)
            held.extend(maximum(score(D,omitted),physical)[omitted])
        results['D_held']=np.array(held)
    return results,supported,len(physical)
