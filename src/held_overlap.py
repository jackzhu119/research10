"""S525. Hold one query at a time on blind training-overlap components."""
import numpy as np
import pandas as pd
from first_order import BASE,tab
from rotation_decomposition import save
from typing_packets import digest
from fit_forecasts import load,CHECK
from pooled_epochs import ARMS
from verify_pooled_epochs import original,seal
from overlap_exclusion import folds

OUT=BASE/'s525out'
K=5


def simplify(edges,n):
    """Direction, lag multiplicity and time order never influence these indicators."""
    if not n:return np.empty((0,2),int)
    a,b=edges[:,:2].T
    x=np.unique(np.minimum(a,b)*n+np.maximum(a,b))
    return np.column_stack((x//n,x%n))


def role_control(y,g,rng):
    z=np.zeros_like(y)
    for j in np.unique(g[y]):
        z[rng.choice(np.flatnonzero(g==j))]=True
    assert z.sum()==y.sum()
    return z


def one(f):
    c=load('clock',f)
    y=load('answers',f)['target'][c['valid']]
    g=c['group'][c['valid']]
    n=len(y)
    assert np.all(np.bincount(g[y])<=1)
    # Assign event folds to a random ordering, with no chronological hints
    # available to the inductive probe (only a train/test edge list).
    q=np.random.default_rng([525,0,f]).permutation(n)
    v=np.argsort(q)
    random=np.random.default_rng([525,1,f]).integers(K,size=n)
    ref=np.random.default_rng([525,2,f]).integers(K,size=n)[g]
    pseudo=role_control(y,g,np.random.default_rng([525,3,f]))
    b=dict(event=random,marked_block=ref,surrogate=pseudo)
    for name in ARMS:
        e,comp,_=original(f,name)
        e=simplify(e,n)
        k=v[e]
        def score(z,partition):
            return folds(z[q],k,partition[q])[v]
        b[name]=score(y,random)
        if name=='recorded':
            assigned=np.random.default_rng([525,4,f]).integers(K,size=n)[comp]
            b['inferred_block']=assigned
            b['component_held']=score(y,assigned)
            b['protocol_held']=score(y,ref)
        if name=='shared_noise':b['new_roles']=score(pseudo,random)
    save(OUT/'calls'/f'{f:03d}.npz',**b)


def run():
    seal()
    d=pd.read_csv(CHECK/'files.csv')
    for i,f in enumerate(d.file,1):
        one(f)
        if i%75==0:print('crossfit',i,flush=True)
    s=digest(list((OUT/'calls').glob('*.npz')))
    assert s['files']==371
    tab(525,'seal',[s]);print(s)


if __name__=='__main__':run()
