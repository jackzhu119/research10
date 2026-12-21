"""Coupled potential signals, two prompt schedules, and separate closed-loop trajectories."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.signal import lfilter
from native_signal import Axes,DEFAULT,simulate
from marginal_reference import Marginal,Pool

def fixture(route,seed):
    d=len(route);w=2*d
    seq=[np.random.default_rng([20261221,120,seed,['H','HH','HV'].index(route),j]) for j in range(3)]
    labels=[np.concatenate([s.permutation(np.arange(1,w+1)) for _ in range(25//w+1)])[:25] for s in seq[1:]]
    noise=seq[0].normal(size=(25,151,4))*np.sqrt(.19)
    noise[:,0]/=np.sqrt(.19)
    amp=np.exp(-1+.35*lfilter([1],[1,-.9],noise,axis=1))
    x=amp[:,:,1]-amp[:,:,0]
    y=-amp[:,:,2:4].sum(-1) if route=='HV' else -amp[:,:,:2].sum(-1)
    return np.stack([x,y],axis=2)[:,:,:d],labels

def response(route,method,x,y):
    w=len(route)*2;init=DEFAULT[:len(route)]
    if method=='actual':m=Axes(init,route)
    elif method=='horizon':m=Pool(w*750,init)
    elif method=='marginal':m=Marginal(w,750,init)
    else:raise ValueError('Unknown reference')
    path=[];out=[]
    for raw,k in zip(x,y,strict=True):
        a=m.affine()
        e,n=simulate(raw,a)
        if n<1:raise ArithmeticError('Unresolved coupled path')
        path.append(a);out.append((e,n))
        if method=='actual':m.consume(k,raw[:n])
        else:m.consume(raw[:n])
    return np.array(path),np.array(out)

def unit(start):
    out=[]
    for seed in range(start,start+16):
        for route in ('H','HH','HV'):
            raw,y=fixture(route,seed)
            for key in ('actual','marginal','horizon'):
                (a,x),(b,z)=[response(route,key,raw,t) for t in y]
                if key!='actual':
                    # Equal affine, same input, no feedback dependence of the source:
                    # all updates, not just the first-contact codes, are identical.
                    np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(x,z)
                assert np.array_equal(a[0],b[0]) and np.array_equal(x[0],z[0])
                out.append(dict(seed=seed,route=route,model=key,events=len(y[0]),
                    address_changed=(y[0]!=y[1]).sum(),affine_changed=np.any(a!=b,axis=(1,2)).sum(),
                    joint_changed=np.any(x!=z,axis=1).sum(),time_changed=(x[:,1]!=z[:,1]).sum(),
                    edge_changed=(x[:,0]!=z[:,0]).sum(),hit_A=(x[:,0]==y[0]).sum(),hit_B=(z[:,0]==y[1]).sum(),
                    steps_A=x[:,1].sum(),steps_B=z[:,1].sum()))
    return out

def run(dest,workers,seeds=1024):
    if seeds%16:raise ValueError('Use batches of 16 independent seeds')
    with ProcessPoolExecutor(workers) as pool:
        v=pd.DataFrame([a for part in pool.map(unit,range(1,seeds+1,16)) for a in part])
    r=v.drop(columns='seed').groupby(['route','model']).sum()
    assert len(r)==9 and r.events.eq(seeds*25).all()
    r['seeds']=seeds
    dest.mkdir(exist_ok=True,parents=True);r.to_csv(dest/'coupled.csv')
    print(r[['events','address_changed','affine_changed','joint_changed','time_changed','edge_changed']].to_string())
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
