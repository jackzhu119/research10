"""S569. Frozen-EEG resplit controls for one positive or none per inquiry."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from matrix_views import CB,seal,load,name
from first_order import BASE,ROOT,tab
from priority_external import HELD,OUT as FIT,stamp
from typing_packets import digest
from rotation_decomposition import save
from bci_audit_cli import split_audit
from waveform_overlap import partition
from pair_audit import assess,contacts
from safe_epochs import audit
from pair_exclusion import overlap

OUT=BASE/'s569out'
MODES=['recorded','shared','independent','permuted']
SCOPES=['all','within','between']


def graph(edges,n):
    a=np.zeros((n,n),bool)
    i,j=edges[:,:2].T
    a[i,j]=a[j,i]=True
    return a


def choices(folds,edges,truth,outer):
    """Each outer model fits 80 other inquiries. Stress uses allowed inner labels only."""
    p=np.zeros(len(folds),bool)
    for k in range(5):
        for f in range(5):
            train=np.flatnonzero((folds!=f)&(outer==k))
            test=(folds==f)&(outer==k)
            p[test]=contacts(edges,train,truth[train],len(folds))[test]
    return p


def blind(x,order,p,folds):
    info,z=split_audit(dict(windows=np.ascontiguousarray(x[order]),fold=folds[order]),5,[569,p,4])
    e=z['informative'].copy()
    e[:,:2]=order[e[:,:2]]
    inv=np.argsort(order)
    out=dict(edges=e,t=z['relative'][inv],component=z['component'][inv],raw=info['candidates'])
    if 'fold'in z:out['safe']=z['fold'][inv]
    return out


def base(x):
    a=x.astype(np.float64)
    return (a-a[:,:60].mean(1,keepdims=True)).astype(np.float32)


def wave(p):
    f=name(CB,p,1,'cal')
    x=load('wave',f)['pz']
    t=load('onset',f)['t']
    idx=t[:,None]+np.arange(-60,180)
    rng=np.random.default_rng([569,p,2])
    a=base(x[idx])
    permuted=rng.permuted(a.reshape(len(t),16,15),axis=2).reshape(a.shape)
    np.testing.assert_allclose(a.reshape(len(t),16,15).sum(2,dtype=float),
                       permuted.reshape(len(t),16,15).sum(2,dtype=float),rtol=1.e-14,atol=1.e-9)
    return [a,base(rng.standard_normal(len(x))[idx]),base(rng.standard_normal(idx.shape)),permuted]


def one(p):
    f=name(CB,p,1,'cal')
    order=np.random.default_rng([569,p,1]).permutation(1000)
    fold=np.random.default_rng([569,p]).integers(5,size=1000)
    out=dict(order=order,fold=fold)
    arrays=wave(p)
    for k,a in zip(MODES,arrays):
        r=blind(a,order,p,fold)
        out.update({k+'_'+h:v for h,v in r.items()})
    save(OUT/'graphs'/f,**out)
    return len(out['recorded_edges'])


def decisions(y,x,G):
    # Administrative indices known only for forecast and verification.
    n=len(y)//10
    assert n==20
    groups=np.repeat(np.arange(n),10)
    if not np.all(groups[G.nonzero()[0]]==groups[G.nonzero()[1]]):
        raise ValueError('cross-decision edge')
    v=[]
    for i in range(n):
        ix=slice(i*10,i*10+10)
        v.append((y[ix],x[ix],G[ix,ix]))
    return v


def forecast(p):
    f=name(CB,p,1,'cal')
    y=load('role',f)['y']
    t=load('onset',f)['t']
    truth=overlap(t,236)
    with np.load(FIT/'model'/f)as a:x=a['eeg'].ravel();outer=a['folds']
    with np.load(OUT/'graphs'/f)as a:
        g=graph(a['recorded_edges'],len(t))
        fold=a['fold']
        safe=a['recorded_safe']
        hits={}
        for k in MODES:
            e=a[k+'_edges']
            hits[k]=choices(fold,e,y,outer)
        hits['safe']=choices(safe,a['recorded_edges'],y,outer)
    result=[]
    for tag,z in [('clock',truth),('blind',g)]:
        for k in range(5):
            v=outer==k
            d=assess(decisions(y[v],x[v],z[np.ix_(v,v)]))
            for h,u in d.items():
                result.append(dict(person=p,graph=tag,model=k,scope=h,**u))
    save(OUT/'predictions'/f,**hits)
    return result


def signature():
    return [dict(key=k,**digest(list((OUT/k).glob('*.npz'))))for k in ['graphs','predictions']]+[
        dict(key='expected',**digest([OUT/'expected.csv']))]


def run():
    seal(CB,True)
    assert stamp()==pd.read_csv(ROOT/'results/S567/seal.csv').to_dict('records')
    with ProcessPoolExecutor(3)as pool:
        counts=list(pool.map(one,HELD))
        v=list(pool.map(forecast,HELD))
    frame=pd.DataFrame([a for group in v for a in group])
    assert len(frame)==600
    frame.to_csv(OUT/'expected.csv',index=False)
    m=signature()
    tab(569,'seal',m);print(sum(counts),m,flush=True)


if __name__=='__main__':run()
