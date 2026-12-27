"""S529. Take the informative subset of existing four-channel matches."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from fit_multichannel import SIG,OUT as OLD,restored,load,CHECK
from held_overlap import simplify,folds
from waveform_overlap import partition
from varying_overlap import varying
from rotation_decomposition import save
from typing_packets import digest

OUT=BASE/'s529out'


def permute(f,x):
    gen=np.random.default_rng([524,0,f])
    c=load('clock',f);v=c['t'][c['valid']]
    gen.standard_normal(int(v[-1])+240 if len(v)else 0)
    gen.standard_normal(x.shape[:2])
    order=gen.permuted(np.broadcast_to(np.arange(240),x.shape[:2]),axis=1)
    return np.take_along_axis(x,order[:,:,None],axis=1)


def one(f):
    with np.load(OLD/'calls'/f'{f:03d}.npz')as z:
        q={k:z[k]for k in ['event','marked_block','inferred_block']}
    with np.load(SIG/f'{f:03d}.npz')as z:x=z['four']
    y=load('answers',f)['target'][load('clock',f)['valid']]
    n=len(x);assert n==len(y)
    ix=np.random.default_rng([525,0,f]).permutation(n)
    back=np.argsort(ix)
    for name,u in [('recorded',x),('permuted',permute(f,x))]:
        e,_,_=restored(f,name)
        a=varying(u,e)
        g,t=partition(n,a)
        save(OUT/name/f'{f:03d}.npz',edges=a,group=g,time=t)
        graph=back[simplify(a,n)]
        def held(part):return folds(y[ix],graph,part[ix])[back]
        q[name]=held(q['event'])
        if name=='recorded':
            q['component_held']=held(q['inferred_block'])
            q['protocol_held']=held(q['marked_block'])
    save(OUT/'calls'/f'{f:03d}.npz',**q)


def run():
    d=pd.read_csv(CHECK/'files.csv')
    graphs=pd.read_csv(ROOT/'results/S527/graphs.csv').set_index('view')
    for name,p in [('input',SIG),('recorded',OLD/'recorded'),('permuted',OLD/'permuted')]:
        assert digest(list(p.glob('*.npz')))==graphs.loc[name].to_dict()
    with ProcessPoolExecutor(2)as pool:
        for i,_ in enumerate(pool.map(one,d.file),1):
            if i%100==0:print(i,flush=True)
    tab(529,'graphs',[dict(view=k,**digest(list((OUT/k).glob('*.npz'))))for k in ['recorded','permuted']])
    z=digest(list((OUT/'calls').glob('*.npz')))
    assert z['files']==371
    tab(529,'seal',[z]);print(z)


if __name__=='__main__':run()
