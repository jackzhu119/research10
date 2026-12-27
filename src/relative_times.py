"""S458. Relative order from the contents of shuffled fixed-length EEG epochs alone.

The observer receives a tensor of waveforms. No electrode values, thresholds
or random seeds are inferred from event flags. Folds group both device sessions.
"""
import numpy as np
import pandas as pd
import sys
from scipy.io import loadmat
from first_order import BASE,tab
from independent_clock import isolate
from additional_marker_sources import HOME as RAW,filenames
from rotation_decomposition import save
from marker_views import windows
from terminal_views import FS

HOME=BASE/'s458views'
MODES=['sign','raw','noise','disjoint','reverse','roll','bins']
MIN_ROWS=3
OFFSETS=np.arange(-round(.2*FS),round(.6*FS))

def signature(x):
    """16 sign bits per difference, deterministic zero handling."""
    if x.ndim!=3 or x.shape[2]!=16 or not np.isfinite(x).all():raise ValueError('16 finite channels')
    a=np.packbits(x[:,1:]>x[:,:-1],axis=2)
    return a[:,:,0].astype(np.uint16)*np.uint16(256)+a[:,:,1].astype(np.uint16)

def relations(x,raw=False):
    """Longest exact suffix of one snippet equal to the prefix of another."""
    a=x[:,:,0] if raw else signature(x)
    n,L=a.shape
    start=np.zeros((n,n),int)
    if L<MIN_ROWS:return start
    for right in range(n):
        candidate=np.nonzero((a[:,:L-2]==a[right,0])&(a[:,1:L-1]==a[right,1])&(a[:,2:]==a[right,2]))
        for left,shift in zip(*candidate):
            if left==right or shift==0 or start[left,right]:continue
            if not np.array_equal(a[left,shift:],a[right,:L-shift]):continue
            if raw and not np.array_equal(x[left,shift:],x[right,:L-shift]):continue
            start[left,right]=shift
    return start

def offsets(graph):
    """Solve t[b] - t[a] = graph[a,b] on every edge. Fail closed on conflict."""
    if graph.ndim!=2 or len(graph)!=graph.shape[1] or len(graph)==0 or (graph<0).any():
        raise ValueError('invalid relation matrix')
    n=len(graph)
    t=np.full(n,np.iinfo(np.int64).min,dtype=np.int64)
    seen=np.zeros(n,bool)
    loops=0
    components=0
    for root in np.arange(n):
        if seen[root]:continue
        components+=1
        stack=[root];t[root]=0;seen[root]=True
        while stack:
            a=stack.pop()
            for b in np.flatnonzero((graph[a]>0)|(graph[:,a]>0)):
                d=graph[a,b] if graph[a,b] else -graph[b,a]
                if not seen[b]:
                    t[b]=t[a]+d;seen[b]=True;stack.append(b)
    i,j=np.nonzero(graph)
    loops=int(np.sum(t[j]-t[i]!=graph[i,j]))
    ok=components==1 and loops==0 and len(np.unique(t))==n
    return t-t.min()if ok else np.full(n,-1,dtype=int),components,loops

def solve(x,raw=False):
    G=relations(x,raw)
    t,c,err=offsets(G)
    return t,G,c,err

def decode(x,mode,p,rng):
    if mode!='raw':
        x=x*rng.uniform(.5,2.,size=(len(x),1,16))+rng.uniform(-100,100,size=(len(x),1,16))
    t,G,c,err=solve(x[p],raw=mode=='raw')
    b=np.argsort(p)
    return t[b],G[b][:,b],c,err

def views(X,u,rng):
    x=X[u[:,None]+OFFSETS]
    start=u-u.min()
    W=len(OFFSETS)
    n=rng.normal(size=(start[-1]+W,16))
    shared=n[start[:,None]+np.arange(W)]
    separate=rng.normal(size=x.shape)
    b=windows(X,u,FS,7)[1].reshape(12,12,16)
    sh=(np.arange(W)+rng.integers(0,W,size=(12,1)))%W
    return dict(sign=x,raw=x,noise=shared,disjoint=separate,reverse=x[:,::-1],
                roll=x[np.arange(12)[:,None],sh],bins=b)

def extract(file,path):
    who=int(file.split('_')[1]);dev=file.split('_')[2].split('.')[0]
    A=loadmat(path)['data']
    if A.shape[0]<A.shape[1]:A=A.T
    # The same disclosed 12-epoch grouping is given to all observers.
    # Activity read from 16 sensors only. Use pulse presence, no time column.
    on=np.flatnonzero((A[:,18]>0)|(A[:,19]>0)).reshape(-1,12)
    assert len(on)==60
    X=A[:,1:17].astype(float)
    assert (on.min()+OFFSETS.min()>=0)and (on.max()+OFFSETS.max()<len(A))
    prediction=[];checks=[]
    for k,u in enumerate(on):
        rng=np.random.default_rng([458,who,1 if dev=='PC'else 2,k])
        a=views(X,u,rng)
        b=[]
        for mode in MODES:
            p=rng.permutation(12)
            s,G,c,err=decode(a[mode],mode,p,rng)
            # Reveal ground truth only for auditing after a blind solve.
            true=u-u[0]if mode!='reverse'else u[-1]-u
            valid=np.all(s>=0)
            actual=true[None,:]-true[:,None]
            incorrect=np.sum((G>0)&(G!=actual))
            checks.append(dict(person=who,device=dev,index=k,mode=mode,connected=c==1,
                   components=c,edges=np.count_nonzero(G),spurious=incorrect,
                   isolated=np.sum((G+G.T).sum(axis=1)==0),solved=valid,conflicts=err,
                   exact=bool(np.array_equal(s,true)),error=int(np.max(np.abs(s-true)))if valid else 0))
            b.append(s)
        prediction.append(b)
    out=HOME/dev
    dest=out/('%02d.npz'%who)
    save(dest,predicted=np.stack(prediction))
    pd.DataFrame(checks).to_csv(dest.with_suffix('.csv'),index=False)

def run():
    for j,file in enumerate(filenames('vr')):
        p=RAW/'vr'/('%02d'%(1+j//6))/file
        name=p.stem.split('_')
        if not (HOME/name[-1]/(name[1]+'.csv')).exists():
            extract(file,p)
    table=pd.concat(pd.read_csv(f)for f in sorted(HOME.glob('*/*.csv')))
    assert len(table)==42*60*len(MODES)and not table.duplicated(['person','device','index','mode']).any()
    out=[]
    for subset,f in [('primary',table[table.person!=1]),('all',table)]:
        for (dev,mode),z in f.groupby(['device','mode']):
            out.append(dict(subset=subset,device=dev,mode=mode,people=z.person.nunique(),groups=len(z),
                 **z[['connected','edges','spurious','isolated','solved','conflicts','exact']].sum().to_dict(),
                 max_error=z.error.max()))
    tab(458,'recovery',out)
    print(pd.DataFrame(out).query("subset=='primary'")[['device','mode','groups','solved','exact','spurious','max_error']].to_string(index=False))

if __name__=='__main__':run()
