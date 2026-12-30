"""Calibration only. Freeze donor rules, two-site and spare choices for every visit."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import sys
import numpy as np
import pandas as pd
from longitudinal_source import (PEOPLE,JOBS,VISITS,name,SITES,EDGES,verify as inputs_ok,
                                   DATA,BASE,ROOT,save,tab,path,digest,check)
import longitudinal_design as schedule
from spare_lock import strategy,arm
from bipolar_choice import centered,folds,refit,choose
from flash_lda import moments,head
OUT=BASE/'s734models'
TRIPLES=np.array(list(combinations(range(8),3)))


def project(x):
    z=centered(x)
    return (z-z.mean(1,keepdims=True)).reshape(len(z),-1)


def combine(model):
    return np.r_[model[0],model[1]]


def file(p,v):
    return OUT/name(p,v)


def fit(job):
    i,j=job
    with np.load(path(i,j))as q:
        assert set(q.files)=={'x','y','command','sites'} and tuple(q['sites'])==SITES
        x,y,c=q['x'],q['y'],q['command']
    assert x.shape==(1600,8,12) and y.sum()==200
    assert np.array_equal(np.bincount(c),np.full(20,80))
    f=folds(c,734)
    e,v,w=choose(x,y,c,f)
    np.testing.assert_array_equal(e,EDGES)
    r=v.mean(0)
    np.testing.assert_array_equal(w,arm.weights(r))
    pair=np.stack([combine(refit(x[:,k],y))for k in EDGES])
    dense=combine(head(moments(project(x),y)))
    st=strategy(e,r,x,y,f)
    # Fit all possible triples separately for forward audit of transferred choices.
    trip=np.stack([combine(arm.fit(x[:,t],y))for t in TRIPLES])
    assert np.isfinite(np.r_[pair.ravel(),trip.ravel(),dense]).all()
    save(file(i,j),rank=r,choice=w,pair=pair,dense=dense,trip=trip,**st)
    a=st['probability']
    return dict(phase='source'if j==1 else'later',records=1,commands=20,flashes=len(y),
            pair_fits=40*len(e),extension_fits=40*len(st['triples']),final_pair_fits=len(pair),
            final_triple_fits=len(trip),final_dense_fits=1,tied_core=int((w>0).sum()>1),
            protected_differs_from_intact=int(not np.allclose(a[0],a[1])),
            protected_differs_from_average=int(not np.allclose(a[0],a[3])))


def seal():
    return digest([file(i,j)for i,j in JOBS]+[OUT/'donors.npz'])


def verify():
    assert seal()==pd.read_csv(ROOT/'results/S734/model_seal.csv').to_dict('records')[0]
    inputs_ok();schedule.verify()


def main():
    schedule.verify();inputs_ok()
    with ProcessPoolExecutor(3)as pool:
        data=pd.DataFrame(pool.map(fit,JOBS,chunksize=2))
    v=[]
    for i in PEOPLE:
        with np.load(file(i,1))as d:v.append(d['rank'])
    v=np.stack(v)
    a=np.stack([arm.weights(np.delete(v,i,axis=0).mean(0))for i in range(len(v))])
    save(OUT/'donors.npz',choice=a,source=v)
    agg=data.groupby('phase').sum().reset_index()
    tab(734,'training',agg)
    tab(734,'model_seal',[seal()])
    verify()
    print(agg.to_string(index=False))


if __name__=='__main__':main()
