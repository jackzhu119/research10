"""Recompute per-candidate sums without saving individual epochs.

Inputs are either a local restored tree or the same already archived public
source bytes obtained on demand. Verify both file and decoded signal hashes.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os
import sys
import hashlib
import io
import json
import time
import requests
import numpy as np
from scipy.io import loadmat
from appliance import streams, parse
from appliance_native import catalog, describe, digest, sparse
from first_order import BASE

OUT=BASE/'s383features'


def bags(x,positions,items,k):
    ix=np.array(positions)[:,None]+np.arange(-100,300)
    assert ix.min()>=0 and ix.max()<len(x)
    x=x[ix].astype(float)
    x-=x[:,0:1]
    sums=np.stack([x[items==j].sum(0) for j in range(k)])
    assert np.all(np.bincount(items,minlength=k)==10)
    return (sums-sums.mean(1,keepdims=True)).astype('float32')


def source(r,mirror=None):
    if mirror is not None:
        return (mirror/r['dataset']/r['file']).read_bytes()
    for j in range(5):
        try:
            url=r['url'] if j<3 else 'https://raw.githubusercontent.com/jml226/Home-Appliance-Control-Dataset/main/'+r['repository']
            a=requests.get(url,timeout=(12,60))
            a.raise_for_status()
            if 'sha256:'+digest(a.content)!=r['identity']:raise ValueError('public release has changed')
            return a.content
        except (requests.RequestException,ValueError):
            if j==4:raise
            time.sleep(2**j)


def run(g,mirror=None):
    records={v['source'][0]:v for v in streams(json.loads((BASE/'s281'/(g+'.json')).read_bytes()))}
    meta={describe(r).key:r for r in catalog() if r['dataset']=='Appliance-'+g and describe(r)}
    out=OUT/g
    out.mkdir(parents=True,exist_ok=True)
    def one(key):
        v=records[key]
        path=out/(key+'.npz')
        if path.exists():
            with np.load(path) as q:assert q['signal_hash'].item()==v['hashes'][0]
            return
        frames=[f for f in parse(v)[0] if f.eligible]
        assert len(frames)==1
        f=frames[0]
        try:
            b=source(meta[key],mirror)
        except (requests.RequestException,ValueError):
            print('source unavailable, needs verified private mirror',key,flush=True)
            return
        assert v['source'][13]==digest(b)
        assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==v['source'][14]
        mat=loadmat(io.BytesIO(b),variable_names=['sig_vec','trigger'])
        x=np.ascontiguousarray(mat['sig_vec'].T)
        t=mat['trigger'].ravel()
        assert v['hashes']==[digest(x),digest(t)] and sparse(key,t)==v['clock']
        ids=np.array(f.digits)-1
        A=bags(x,f.ticks,ids,f.k)
        assert np.isfinite(A).all()
        tmp=path.with_suffix('.part')
        with tmp.open('wb') as w:np.savez(w,sums=A,signal_hash=v['hashes'][0])
        with np.load(tmp)as q:assert np.array_equal(q['sums'],A)
        tmp.replace(path)
    keys=sorted(key for key,v in records.items() if key[4]=='Q' and any(f.eligible for f in parse(v)[0]))
    with ThreadPoolExecutor(4) as pool:list(pool.map(one,keys))
    assert len(list(out.glob('*.npz')))==len(keys)
    print(g,len(keys),sum(p.stat().st_size for p in out.glob('*.npz')),flush=True)


if __name__=='__main__':
    root=Path(os.environ['APPLIANCE_RESTORE']) if 'APPLIANCE_RESTORE'in os.environ else None
    for g in sys.argv[1:]:run(g,root)
