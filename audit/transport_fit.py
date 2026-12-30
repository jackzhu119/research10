"""S672. Refit both pipelines. Never pass a held label to the estimator."""
import sys,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from transport_splits import (ARMS,ALL,REC,BASE,ROOT,inputs,tab,splits,save,digest,verify)
from benchmark_models import KINDS,learn,replay

MODEL=BASE/'s672fit'


def path(g,i,mode,j):
    return MODEL/g/f'{i:03d}'/f'{mode}-{j}.npz'


def paths(g):
    return [path(g,i,k,j)for i in REC[g][1]for k in ARMS for j in range(5)]


def train(item):
    g,i=item
    x,roles,_,_=inputs(g,i)
    y=roles.ravel()
    t0=time.monotonic()
    for mode,f in splits(g,i).items():
        for j in range(5):
            p=path(g,i,mode,j)
            te=np.flatnonzero(f==j)
            if p.exists():
                with np.load(p)as a:
                    np.testing.assert_array_equal(a['test'],te)
                    assert a['scores'].shape==(2,len(te))
                continue
            fit=learn(x[f!=j],y[f!=j],x[te])
            save(p,test=te,models=KINDS,**fit)
    print(g,i,len(y),round(time.monotonic()-t0,2),flush=True)
    return g,i


def seal():
    verify()
    checks=[]
    for g,i in ALL:
        x,roles,_,_=inputs(g,i)
        for k,f in splits(g,i).items():
            for j in range(5):
                with np.load(path(g,i,k,j))as a:
                    ix=np.flatnonzero(f==j)
                    np.testing.assert_array_equal(a['test'],ix)
                    assert a['models'].tolist()==KINDS
                    s=x[ix].reshape(len(ix),-1)@a['aux']+a['offset']
                    r=replay(x[ix],**{t:a[t]for t in ('flt','erp','base','w','b')})
                    np.testing.assert_allclose([s,r],a['scores'],atol=1.e-6,rtol=0)
                    assert np.isfinite(a['scores']).all()and not a['flips']
                    checks.append(dict(panel=g,mode=k,fits=1,events=len(ix),max_iter=int(a['steps']),
                          convergence=int(a['convergence']),alerts=int(a['warnings']),
                          max_replay=a['error'].item(),flips=int(a['flips'])))
                    if a['warnings']:print('warnings',a['descriptions'][:3])
    assert len(checks)==840
    d=pd.DataFrame(checks)
    tab(672,'seal',[dict(panel=g,**digest(paths(g)))for g in REC])
    tab(672,'verify',d.groupby(['panel','mode']).agg({k:'max'if k.startswith('max_')else'sum'
                          for k in d if k not in ['panel','mode']}).reset_index())


if __name__=='__main__':
    if sys.argv[1]=='fit':
        verify()
        with ProcessPoolExecutor(int(sys.argv[2]))as pool:list(pool.map(train,ALL))
    elif sys.argv[1]=='seal':seal()
    else:raise ValueError()
