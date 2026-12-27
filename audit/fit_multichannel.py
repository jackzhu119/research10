"""S527. Fit no thresholds. Validate four-sensor overlap in all original files."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import json,numpy as np,pandas as pd
from first_order import BASE,ROOT,tab
from fit_views import parse,COMMON
from fit_bids import SOURCE,ID,objects,checked
from fit_forecasts import load,CHECK
from pooled_epochs import INP,KEY
from rotation_decomposition import save
from typing_packets import digest
from waveform_overlap import partition
from multichannel_overlap import consensus
from held_overlap import simplify,folds,OUT as S525,K

SIG=BASE/'s527views'
OUT=BASE/'s527out'


def extract(job):
    k,f=job
    path=SOURCE/ID/f['file']
    stamp=checked(path,f)
    names,fs,_=parse(path.with_suffix('.vhdr'))
    assert np.isclose(fs,300)
    c=load('clock',k)
    t=c['t'][c['valid']]
    # Exactly the scaling and baseline convention of S516 Pz.
    v=np.fromfile(path,dtype='<f4').reshape(-1,len(names))
    x=np.column_stack([v[:,names.index(name)].astype(float)*.1 for name in COMMON])
    # Contiguous last-axis reduction in S516 is important for bitwise parity.
    def sensor(trace):
        b=trace[t[:,None]+np.arange(-60,180)]
        return (b-b[:,:60].mean(1,keepdims=True)).astype(np.float32)
    b=np.stack([sensor(z)for z in x.T],axis=2)
    np.testing.assert_array_equal(b[:,:,COMMON.index('Pz')],load('wave',k)['pz'])
    save(SIG/f'{k:03d}.npz',four=b)
    return stamp


def blinded(k):
    with np.load(SIG/f'{k:03d}.npz')as a:x=a['four']
    X=np.empty_like(x)
    # Construct exactly the S524 per-row permutation for all four channels.
    order=np.random.default_rng([524,0,k])
    c=load('clock',k);v=c['t'][c['valid']]
    order.standard_normal(int(v[-1])+240 if len(v)else 0)
    order.standard_normal(x.shape[:2])
    pi=order.permuted(np.broadcast_to(np.arange(240),x.shape[:2]),axis=1)
    X=np.take_along_axis(x,pi[:,:,None],axis=1)
    with np.load(KEY/f'{k:03d}.npz')as a:keys={z:a[z]for z in ['recorded','permuted']}
    for name,w in [('recorded',x),('permuted',X)]:
        view=w[keys[name]]
        with np.load(INP/name/f'{k:03d}.npz')as s:
            np.testing.assert_array_equal(view[:,:,COMMON.index('Pz')],s['samples'])
        edges=consensus(view)
        ids,t=partition(len(view),edges)
        save(OUT/name/f'{k:03d}.npz',edges=edges,group=ids,time=t)


def restored(f,name):
    with np.load(KEY/f'{f:03d}.npz')as a:k=a[name]
    with np.load(OUT/name/f'{f:03d}.npz')as a:e,b,w=a['edges'].astype(int),a['group'],a['time']
    e[:,:2]=k[e[:,:2]]
    return e,b[np.argsort(k)],w[np.argsort(k)]


def crossfit(f):
    with np.load(S525/'calls'/f'{f:03d}.npz')as a:q={name:a[name]for name in ['event','marked_block']}
    c=load('clock',f)
    y=load('answers',f)['target'][c['valid']]
    n=len(y)
    ix=np.random.default_rng([525,0,f]).permutation(n)
    back=np.argsort(ix)
    for name in ['recorded','permuted']:
        e,b,_=restored(f,name)
        graph=back[simplify(e,n)]
        def held(part):return folds(y[ix],graph,part[ix])[back]
        q[name]=held(q['event'])
        if name=='recorded':
            part=np.random.default_rng([525,4,f]).integers(K,size=n)[b]
            q.update(inferred_block=part,component_held=held(part),protocol_held=held(q['marked_block']))
    save(OUT/'calls'/f'{f:03d}.npz',**q)


def run():
    files=sorted([a for a in objects()if a['file'].endswith('.eeg')],key=lambda a:a['file'])
    with ProcessPoolExecutor(3)as pool:
        verified=list(pool.map(extract,enumerate(files)))
        s=pd.read_csv(ROOT/'results/S516/release.csv').set_index('extension')
        assert sha256(''.join(verified).encode()).hexdigest()==s.loc['.eeg','sha256']
        for i,_ in enumerate(pool.map(blinded,range(len(files))),1):
            if i%80==0:print('checked',i,flush=True)
        tab(527,'graphs',[dict(view=name,**digest(list(path.glob('*.npz'))))for name,path in
              [('input',SIG),('recorded',OUT/'recorded'),('permuted',OUT/'permuted')]])
        list(pool.map(crossfit,range(len(files))))
    q=digest(list((OUT/'calls').glob('*.npz')))
    assert q['files']==len(files)==371
    tab(527,'seal',[q]);print(q)


if __name__=='__main__':run()
