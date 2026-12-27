"""S524. Unlabelled singly pooled recordings and anonymous controls."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from first_order import BASE,tab
from fit_forecasts import load,CHECK
from rotation_decomposition import save
from typing_packets import digest
from waveform_overlap import compatible,partition

INP=BASE/'s524views'
KEY=BASE/'s524keys'
OUT=BASE/'s524out'
ARMS=['recorded','shared_noise','independent','permuted']


def center(u):
    return (u-u[:,:60].mean(1,keepdims=True)).astype(np.float32)


def make(k):
    x=load('wave',k)['pz']
    c=load('clock',k)
    n,w=x.shape
    assert w==240
    t=c['t'][c['valid']]
    rng=np.random.default_rng([524,0,k])
    trace=rng.standard_normal(int(t[-1])+w if n else 0)
    white=center(trace[t[:,None]+np.arange(w)])
    z=dict(recorded=x,shared_noise=white,independent=center(rng.standard_normal(x.shape)),
           permuted=rng.permuted(x,axis=1))
    hidden={}
    for a,name in enumerate(ARMS):
        key=np.random.default_rng([524,1,k,a]).permutation(n)
        save(INP/name/f'{k:03d}.npz',samples=z[name][key])
        hidden[name]=key
    save(KEY/f'{k:03d}.npz',**hidden)


def infer(path):
    with np.load(path)as b:x=b['samples']
    e=compatible(x)
    g,t=partition(len(x),e)
    save(OUT/path.parent.name/path.name,edges=e,group=g,time=t)


def run():
    d=pd.read_csv(CHECK/'files.csv')
    with ProcessPoolExecutor(3)as pool:
        for i,_ in enumerate(pool.map(make,d.file),1):
            if i%125==0:print('prepared',i,flush=True)
        for j,_ in enumerate(pool.map(infer,sorted(INP.glob('*/*.npz'))),1):
            if j%250==0:print('scanned',j,flush=True)
    out=[]
    for label,paths in [('inputs',INP.glob('*/*.npz')),('keys',KEY.glob('*.npz')),('calls',OUT.glob('*/*.npz'))]:
        out.append(dict(view=label,**digest(list(paths))))
    assert [v['files']for v in out]==[1484,371,1484]
    tab(524,'seal',out);print(out[-1])


if __name__=='__main__':run()
