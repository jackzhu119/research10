"""S493. Blind calls. Control generator may access clocks, but the solver never does."""
import sys,hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from first_order import BASE,tab
from cadence_inputs import OUT as DATA
from erp_extract import eeg_view
from interval_integral import predict
from rotation_decomposition import save

OUT=BASE/'s493out'
GROUPS=('EP','SP','BNCI','Noble')
MODES={'recorded':('integral','single','previous'),'gaussian':('integral',),'separate':('integral',)}


def poolsteps(frame,arrays):
    cache={}
    for tag,w in frame.groupby('tag'):
        for p in w.person.unique():
            f=w.file[w.person!=p]
            if not len(f):raise ValueError('no donor')
            d=np.concatenate([np.diff(arrays[g])for g in f])
            if not np.all(d>0):raise ValueError('clock')
            cache[tag,p]=int(np.rint(np.median(d)))
    return cache


def control(times,order,rate,h,rng):
    edges=np.ceil(np.arange(-4,13)*rate/20).astype(int)
    width=edges[-1]-edges[0]
    n=len(times)
    def box(t):
        x=rng.normal(size=(t[-1]+edges[-1],h))
        w=eeg_view(x,dict(tick=t,rate=rate))
        assert w['supported'].all()
        return w['x'][order]
    return box(times-times[0]-edges[0]),box(np.arange(n)*width-edges[0])


def call(features,edges,step,mode):
    n=len(features)
    if ((mode=='integral'and edges[-1]-edges[0]<3*step)or
        (mode=='single'and not 0<np.rint(step/np.diff(edges).mean())<features.shape[1]-1)):
        return np.full(2*n+1,-1,int)
    first,route,adj=predict(features.astype(float),edges,step,mode)
    if route is None:route=np.full(n,-1,int)
    return np.r_[first,route,adj]


def estimate(group):
    d=DATA/group
    frame=pd.read_csv(d/'panel.csv')
    times={}
    for v in frame.itertuples():
        with np.load(d/'keys'/v.file)as z:times[v.file]=z['full_time']
    cadence=poolsteps(frame,times)
    rng=np.random.default_rng([493,42]+list(group.encode()))
    output={}
    for v in frame.itertuples():
        step=cadence[v.tag,v.person]
        i=v.Index
        with np.load(d/'signals'/v.file)as z:
            x=z['recorded'];grid=z['grid']
        output[f'{i}_step']=step
        for m in MODES['recorded']:
            output[f'{i}_recorded_{m}']=call(x,grid,step,m)
        with np.load(d/'keys'/v.file)as z:
            t=z['tick'];permutation=z['permutation']
        W,D=control(t,permutation,v.rate,v.sensors,rng)
        assert W.shape==D.shape==x.shape
        for role,data in [('gaussian',W),('separate',D)]:
            output[f'{i}_{role}_integral']=call(data,grid,step,'integral')
    result=OUT/(group+'.npz')
    save(result,**output)
    print(group,len(frame),sorted(set(cadence.values())),flush=True)
    return dict(group=group,bags=len(frame),traces=5*len(frame),sha256=hashlib.sha256(result.read_bytes()).hexdigest())


if __name__=='__main__':
    with ProcessPoolExecutor(3)as pool:tab(493,'seal',list(pool.map(estimate,GROUPS)))
