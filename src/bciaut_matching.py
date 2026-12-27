"""Matched BCIAUT block crossover. Training rows differ, held panels never do."""
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from first_order import ROOT,BASE,tab
from bciaut_tensor import WAVES,OUT
from bciaut_blind import JOBS,PHASES,name,VIEWS,reference,graphs
from verify_bciaut_scores import verify
from rotation_decomposition import save
from typing_packets import digest


def matched(flash,targets,seed):
    ids=np.asarray(flash)
    obj=np.asarray(targets)
    if ids.size%400 or obj.shape!=(50,) or not np.isin(obj,np.arange(8)).all():
        raise ValueError('50 complete blocks with eight choices required')
    k=ids.size//400
    order=ids.reshape(50,k,8)
    if k<2 or not np.all(np.sort(order,axis=-1)==np.arange(8)):
        raise ValueError('one of each item per repetition')
    pairs=[]
    for goal in range(8):
        blocks=np.flatnonzero(obj==goal)
        pairs.extend(blocks[:len(blocks)//2*2].reshape(-1,2))
    rng=np.random.default_rng(seed)
    arms=np.array(pairs)
    flip=rng.integers(2,size=len(arms)).astype(bool)
    arms[flip]=arms[flip,::-1]
    slots=np.arange(ids.size).reshape(order.shape)
    byid=np.take_along_axis(slots,order.argsort(2),axis=2).transpose(0,2,1)
    selected=rng.integers(k,size=(50,8))
    held=np.arange(k)==selected[:,:,None]
    test=byid[held].reshape(50,8)[arms]
    train=byid[~held].reshape(50,8,k-1)[arms].swapaxes(0,1).reshape(2,-1)
    return arms,train,test


def allocate(job):
    p,v=job;f=name(p,v)
    a,b=[reference(f,h)for h in PHASES]
    arms,train,test=matched(b['flash'],b['object'],[558,p,v])
    gap=len(a['y']);N=gap+len(b['y'])
    tr=np.column_stack((np.tile(np.arange(gap),(2,1)),train+gap))
    meta=dict(person=p,visit=v,part='pilot'if p==1 else'held',offered=50,used=arms.size,
                held=test.size,per_arm=len(tr[0]),k=len(b['y'])//400)
    np.testing.assert_array_equal(b['y'][train[0]],b['y'][train[1]])
    np.testing.assert_array_equal(b['flash'][train[0]],b['flash'][train[1]])
    assert len(np.unique(arms))==arms.size and len(np.unique(test))==test.size
    assert not np.intersect1d(train[0],train[1]).size and not np.intersect1d(test,train).size
    np.testing.assert_array_equal(b['y'][test],b['object'][arms][:,:,None]==np.arange(8))
    np.testing.assert_array_equal(b['flash'][test],np.broadcast_to(np.arange(8),test.shape))
    assert np.all(b['object'][arms[:,0]]==b['object'][arms[:,1]])
    np.testing.assert_array_equal(b['block'][test],np.broadcast_to(arms[:,:,None],test.shape))
    for h in (0,1):
        assert np.array_equal(np.unique(b['block'][train[h]]),np.sort(arms[:,h]))
    with np.load(WAVES/f)as x:
        assert x['x'].shape==(N,8,103) and np.isfinite(x['x']).all() and float(x['scale'])>0.
        meta['scale']=float(x['scale'])
    labels=np.r_[a['y'],b['y']]
    save(OUT/'plans'/f,train=tr,test=test+gap,labels=labels[tr[0]],arms=arms)
    return meta


def stamp():
    return [dict(kind=key,**digest(list(d.glob('*.npz'))))for key,d in [('network',WAVES),('plan',OUT/'plans')]]


def check():
    verify()
    q=pd.read_csv(ROOT/'results/S558/seal.csv')
    assert q.to_dict('records')==stamp()


def run(pilot=False):
    if not pilot:verify()
    jobs=JOBS[:7]if pilot else JOBS
    with ProcessPoolExecutor(2)as pool:
        x=pd.DataFrame(pool.map(allocate,jobs))
    d=x.groupby('part').agg(people=('person','nunique'),visits=('visit','size'),offered=('offered','sum'),
        used=('used','sum'),events=('held','sum'),training_per_arm=('per_arm','sum'),
        k_min=('k','min'),k_max=('k','max')).reset_index()
    print(d.to_string(index=False))
    if not pilot:
        x.to_csv(OUT/'allocation.csv',index=False)
        h=stamp()
        assert all(r['files']==105 for r in h)
        tab(558,'allocation',d)
        tab(558,'seal',h)


if __name__=='__main__':run('pilot'in sys.argv)
