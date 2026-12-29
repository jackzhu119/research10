"""S611, sealed without hand truth. Only surviving channels are used at the task site."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from functools import lru_cache
import json
import numpy as np
import pandas as pd
from bipolar_fit import maskset,names,DST
from bipolar_centroid import covariances,Centroids
from rest_ready import BASE,ROOT,VIEWS,CHECK,DEST,verify,tab,save,digest
from rest_mdm import FULL,MOTOR,score,measured,subset

TARGET=BASE/'s611blind'
MASKS=tuple(maskset(5))


@lru_cache(None)
def models():
    for key,file in [('mdm','mdm.npz'),('head','bipolar.npz')]:
        assert digest(DST/file)==pd.read_csv(ROOT/f'results/S611/{key}.csv').iloc[0].sha256
    with np.load(DST/'mdm.npz')as z:v={k:z[k]for k in z.files}
    return Centroids.load(DST/'bipolar.npz'),v


def infer(c,quiet,channels):
    """Dispatch all 29 masks with the same recordings and the same quiet budget."""
    full,v=models()
    both=np.concatenate([quiet,c])if quiet is not None else c
    if quiet is not None:assert len(quiet)==20
    now=[[],[]]
    for mask in MASKS:
        ch=names(mask)
        reduced=measured(both,subset(channels,ch))
        direct=full.retain(ch).raw(covariances(reduced)).mean(0)
        key=''.join(map(str,mask))
        old=score(reduced,v[key+'_inverse'],v[key+'_scale']).mean(0)
        for data,w in zip(now,[direct,old]):data.append(w)
    raw=np.array(now)
    assert np.isfinite(raw).all()
    if quiet is None:return dict(zero=raw)
    return dict(ready=raw[:,:,20:]-raw[:,:,:20].sum(2,keepdims=True)/52.,zero=raw[:,:,20:])


def one(k):
    f=VIEWS/'inputs'/(k+'.npz')
    assert digest(f)==json.loads((CHECK/(k+'.json')).read_text())['inputs']
    with np.load(f)as z:r=infer(z['task'],z['rest'],FULL)
    with np.load(DEST/(k+'.npz'))as s:
        q=np.array([i for i,m in enumerate(MASKS)if len(m)==6])
        assert [list(sorted(set(range(7))-set(MASKS[i])))[0] for i in q]==list(range(6,-1,-1))
        err=max(abs(s['keep']-r['ready'][1,0]).max(),abs(s['refit']-r['ready'][1,q[::-1]]).max())
    assert err<2.e-9
    path=TARGET/(k+'.npz')
    save(path,**r)
    return digest(path),r['ready'].shape[2],err


def hashlist(a):return sha256(''.join(a).encode()).hexdigest()


def seal():
    rows=[]
    with ProcessPoolExecutor(3)as ex:
        for name,keys in verify():
            a=list(ex.map(one,keys))
            rows.append(dict(dataset=name,n=len(a),trials=sum(q[1]for q in a),
                digest=hashlist(q[0]for q in a),worst=max(q[2]for q in a)))
            print(name,len(a),rows[-1]['worst'],flush=True)
    tab(611,'seal',rows)


def sealed():
    s=pd.read_csv(ROOT/'results/S611/seal.csv').set_index('dataset')
    for name,keys in verify():
        assert hashlist(digest(TARGET/(k+'.npz'))for k in keys)==s.loc[name,'digest']
        yield name,keys


if __name__=='__main__':seal()
