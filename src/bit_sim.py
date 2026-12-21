"""S121. Independent within-axis sign assignments on the same potential inputs."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from native_signal import Axes,DEFAULT,simulate
from marginal_sim import fixture
from bit_reference import Binary,bit

def respond(route,raw,y,name):
    s=Axes(DEFAULT,route) if name=='actual' else Binary(route,750,DEFAULT,'axis')
    params=[];edges=[];visible=[]
    for x,k in zip(raw,y,strict=True):
        a=s.affine();params.append(a)
        e,n=simulate(x,a)
        if n<1:raise ArithmeticError('Unresolved simulator')
        visible.append((x[:n]-a[:,0])/a[:,1]);edges.append((e,n))
        if name=='actual':s.consume(k,x[:n])
        else:s.consume(x[:n],int(k>2))
    return np.stack(params),np.stack(edges),np.concatenate(visible)

def unit(start):
    out=[]
    for seed in range(start,start+16):
        for route in ('HH','HV'):
            raw,(y,_)=fixture(route,seed+2048)
            rng=np.random.default_rng([121,seed,int(route=='HV')])
            # Each sign-order pair is flipped or kept independently with probability 1/2.
            label=y.copy()
            for i in range(0,len(label),4):
                flip=rng.integers(0,2,size=2)
                k=label[i:i+4]-1
                label[i:i+4]=(k^flip[k//2])+1
            np.testing.assert_array_equal(bit('axis',y),bit('axis',label))
            for key in ('actual','axis'):
                (a,p,u),(b,q,v)=[respond(route,raw,k,key) for k in (y,label)]
                if key=='axis':
                    for h,l in [(a,b),(p,q),(u,v)]:np.testing.assert_array_equal(h,l)
                out.append(dict(seed=seed,route=route,rule=key,events=len(y),sign_change=(label!=y).sum(),
                    different_transform=(a!=b).any((1,2)).sum(),joint_change=(p!=q).any(1).sum(),
                    edge_change=(p[:,0]!=q[:,0]).sum(),time_change=(p[:,1]!=q[:,1]).sum(),
                    visible_A=len(u),visible_B=len(v),same_path=int(np.array_equal(u,v))))
    return out

def run(dest,workers):
    with ProcessPoolExecutor(workers) as pool:
        t=pd.DataFrame([r for rows in pool.map(unit,range(1,1025,16)) for r in rows])
    assert len(t)==4096
    g=t.groupby(['route','rule'])
    r=g[[k for k in t if k not in ('seed','route','rule')]].sum().join(g.size().rename('seeds'))
    print(r.to_string())
    dest.mkdir(exist_ok=True,parents=True);r.to_csv(dest/'sign_swaps.csv')
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
