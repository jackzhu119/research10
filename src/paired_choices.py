"""Decode two disjoint, labeled pairs in a simultaneous two-stream BCI experiment.

NumPy only. A and B are recorded role labels. No truth labels enter predict().
Scores [repetitions, 2, 12] use matching times for both streams. Route
[repetitions, 12] is a permutation of sanitized group IDs 0..11. IDs 0..5
and 6..11 are the two families. Return fractional top votes [N, 2, 6, 6],
indexed by repetition, family, event for A, event for B. The two families
are selected separately. A single 6 by 6 grid position is not the endpoint.

python paired_choices.py [scores.npz]
Input fields: scores and route, optionally role [N,12] for offline evaluation.
Role codes 1 and 2 each mark one event of each family. Other events have code 0.
This task assumes A and B do not share a group in either family. Do not use it
for a paradigm permitting overlapping selections or unknown eligibility.
"""
import argparse
import json
import numpy as np

def index(route):
    r=np.asarray(route)
    if (r.ndim!=2 or not len(r) or r.shape[1]!=12 or r.dtype.kind not in 'iu'
        or not np.all(np.sort(r)==np.arange(12))):
        raise ValueError('one permutation of sanitized IDs 0..11 per repetition')
    return np.argsort(r,axis=1)

def predict(scores,route,subtract=True):
    ix=index(route)
    x=np.asarray(scores,dtype=np.float64)
    if x.shape!=(len(ix),2,12) or not np.isfinite(x).all():
        raise ValueError('finite colocated [N,2,12] scores required')
    e=np.take_along_axis(x,ix[:,None,:],axis=2).reshape(len(ix),2,2,6)
    a,b=e[:,0],e[:,1]
    if subtract:a,b=a-b,b-a
    q=a[:,:,:,None]+b[:,:,None,:]
    if not np.isfinite(q).all():raise ValueError('assignment scores overflow')
    q[:,:,np.arange(6),np.arange(6)]=-np.inf
    mask=q>=q.max((2,3),keepdims=True)-1e-10
    return mask/mask.sum((2,3),keepdims=True)

def evaluate(prob,role,route):
    ix=index(route)
    p=np.asarray(prob,dtype=np.float64)
    if (p.shape!=(len(ix),2,6,6)or not np.isfinite(p).all()or(p<0).any()
        or not np.allclose(p.sum((2,3)),1,atol=1e-12,rtol=0)
        or np.any(np.diagonal(p,axis1=2,axis2=3)!=0)):raise ValueError('invalid pair votes')
    y=np.asarray(role)
    if y.shape!=ix.shape or not np.isin(y,[0,1,2]).all():raise ValueError('role labels')
    z=np.take_along_axis(y,ix,axis=1).reshape(-1,2,6)
    if not all(np.all((z==k).sum(2)==1)for k in [1,2]):raise ValueError('expected two disjoint roles')
    a,b=[(z==k).argmax(2)for k in (1,2)]
    n,g=np.indices((len(y),2))
    both=p[n,g,a,b].prod(1)
    swapped=p[n,g,b,a].prod(1)
    # Swapping A and B globally leaves a pair of full grid choices unchanged.
    # Forgetting attribution in each family separately allows two more matchings.
    union=(p[n,g,a,b]+p[n,g,b,a]).prod(1)
    return dict(joint=both,swapped=swapped,unordered=both+swapped,located=union,
                A=p.sum(3)[n,g,a].prod(1),B=p.sum(2)[n,g,b].prod(1))

def orientation(scores,route):
    """Return signs for every possible within-family role exchange.
    For fixed events i,j, the score advantage of A=i,B=j over A=j,B=i
    is (e1[i]-e2[i])-(e1[j]-e2[j]). Any event-specific shared term vanishes.
    """
    order=index(route)
    z=np.asarray(scores,dtype=float)
    if z.shape!=(len(order),2,12) or not np.isfinite(z).all():raise ValueError('invalid scores')
    d=np.take_along_axis(z[:,0]-z[:,1],order,axis=1).reshape(-1,2,6)
    delta=d[:,:,:,None]-d[:,:,None,:]
    return (delta>1.e-10).astype(int)-(delta< -1.e-10).astype(int)

def example():
    r=np.tile(np.arange(12),(2,1))
    y=np.tile([1,2,0,0,0,0],(2,2))
    s=np.stack([y==1,y==2],axis=1).astype(float)
    s[1]=0
    return dict(scores=s,role=y,route=r)

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('input',nargs='?')
    path=p.parse_args().input
    if path:
        with np.load(path,allow_pickle=False)as z:a={k:z[k]for k in ('scores','route','role')if k in z}
    else:a=example()
    output=dict(example=not bool(path))
    for key,value in [('raw',False),('difference',True)]:
        v=predict(a['scores'],a['route'],value)
        info=dict(repetitions=len(v),ties=int((v.max((2,3))<1).any(1).sum()))
        if 'role'in a:info.update({k:float(x.mean())for k,x in evaluate(v,a['role'],a['route']).items()})
        output[key]=info
    print(json.dumps(output,indent=2,allow_nan=False))
if __name__=='__main__':main()
