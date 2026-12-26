"""S379. Re-identifying adjacency from overlapping baseline-corrected epochs.

No onsets, stimulus metadata, labels or trained model enter the path solver.
It refuses a nonunique ordering, including a graph with multiple topological sorts.
The recorded target is evaluated *after* the order has been inferred.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from appliance_eeg import BASE,collect,idx,interval
from first_order import LCD,tab

OUT=BASE/'s379out'


def unique_path(d):
    """Unique topological order or None. Report all disjoint starts separately."""
    n=len(d)
    indegree=(d>0).sum(0)
    starts=np.flatnonzero(indegree==0)
    path=[]
    while len(path)<n:
        now=np.flatnonzero(indegree==0)
        if len(now)!=1:return None,starts
        i=now[0]
        path.append(i)
        indegree[i]=-1
        indegree[d[i]>0]-=1
    assert np.all(d[path[:-1],path[1:]]>0)
    return np.array(path),starts


def overlaps(x):
    """Match a suffix to a prefix of length >= half an epoch. Units: input samples.
    Tolerance is a conservative bound for float32 rounding *after* removing a
    separate per-row baseline. No waveform smoothing or re-referencing required.
    """
    n,h=x.shape
    scale=np.max(np.abs(x))
    if not np.isfinite(scale):raise ValueError('nonfinite')
    d=np.zeros((n,n),int)
    if scale==0:return d
    eps=8*np.finfo(np.float32).eps*float(scale)
    u=np.diff(x.astype(float),axis=1)
    # Index first differences. Pre-screen all possible positive overlap lags.
    # Test each selected edge on *all* shared differences before using it.
    sort=np.argsort(u[:,0])
    ref=u[sort,0]
    y=u[:,1:1+h//2]
    lo=np.searchsorted(ref,y-eps,side='left')
    hi=np.searchsorted(ref,y+eps,side='right')
    for i,z in zip(*np.nonzero(hi>lo)):
        lag=z+1
        for j in sort[lo[i,z]:hi[i,z]]:
            if i==j:continue
            if np.max(np.abs(u[i,lag:]-u[j,:-lag]))<=eps:
                if d[i,j]>0:
                    # Repeated constant or periodic signal. Do not claim uniqueness.
                    return np.zeros_like(d)
                d[i,j]=lag
    return d


def exact(x):
    d=overlaps(x)
    a,s=unique_path(d)
    if a is None:return a,s,None
    lags=d[a[:-1],a[1:]]
    t=np.r_[0,np.cumsum(lags)]
    ii,jj=np.nonzero(d)
    dx=t[np.argsort(a)]
    if (dx[jj]-dx[ii]!=d[ii,jj]).any():return None,s,None
    return a,s,t


def approximate(a,lags):
    """Time-shifted mean-free cosine plus one-to-one assignment with one origin.
    Only the row missing an incoming edge is used to guess the first stimulus.
    Cycles are not collapsed or silently repaired.
    """
    n,h,c=a.shape
    score=np.full((n,n),-np.inf)
    for lag in lags:
        x=a[:,lag:]
        y=a[:,:-lag]
        A=(x-x.mean(1,keepdims=True)).reshape(n,-1)
        B=(y-y.mean(1,keepdims=True)).reshape(n,-1)
        dn=np.linalg.norm(A,axis=1)[:,None]*np.linalg.norm(B,axis=1)
        q=np.divide(A@B.T,dn,out=np.full_like(score,-1.),where=dn>0)
        score=np.maximum(score,q)
    u=np.zeros((n+1,n+1))
    u[:n,:n]=score
    np.fill_diagonal(u,-np.inf)
    i,j=linear_sum_assignment(u,maximize=True)
    assert np.array_equal(i,np.arange(n+1))
    first=j[-1]
    edge=np.zeros((n,n),int)
    ix=np.flatnonzero(j[:-1]!=n)
    edge[ix,j[ix]]=1
    path,starts=unique_path(edge)
    assert len(starts)==1 and starts[0]==first
    return first,path


def score(g,coarse=True):
    raw=collect(g,['key','person','wave','lag','order','digits','cue'],'s379features')
    if coarse:
        b=collect(g,['key','phase','frame','flash','digits'])
        test=b.phase=='Q'
        b.key,b.flash,b.digits=b.key[test],b.flash[test],b.digits[test]
        assert len(set(b.key))==len(b.key)==len(raw.key)
        code={f'{v}-{j}':i for i,(v,j) in enumerate(zip(b.key,b.frame[test]))}
        assert set(code)==set(raw.key)
    out=[]
    rng=np.random.default_rng(379)
    for i,key in enumerate(raw.key):
        a=raw.wave[i]
        truth=np.argsort(raw.order[i])
        digits=raw.digits[i]
        y=raw.cue[i]
        k=len(a)//10
        def row(name,first,path,t=None,kind='all'):
            target=digits[first]==y if first is not None else False
            order=path is not None and np.array_equal(truth,path)
            out.append(dict(g=g,key=key,person=raw.person[i],method=name,
                origin_available=int(first is not None),origin_hit=int(first==truth[0]),
                path_available=int(path is not None),full_hit=int(order),
                timing_hit=(int(order and np.array_equal(t,raw.lag[i,path]))) if t is not None else np.nan,
                command=int(target),fractional=int(target) if first is not None else 1/k,
                original_hit=int(digits[truth[0]]==y)))
        p,s,t=exact(a)
        first=p[0] if p is not None else None
        row('Cz_exact',first,p,t)
        # Leakage control: 50 ms windows are shorter than any accepted test lag.
        crop=a[:,100:125]
        q,_,_=exact(crop)
        row('Cz_disjoint',q[0] if q is not None else None,q)
        # Independent additive perturbation breaks byte overlap while order is unchanged.
        noisy=a.astype(float)+rng.standard_normal(a.shape)*np.std(a)*.01
        q,_,_=exact(noisy)
        row('Cz_1pct_noise',q[0] if q is not None else None,q)
        if coarse:
            j=code[key]
            assert np.array_equal(b.digits[j][raw.order[i]]+1,digits)
            x=b.flash[j][raw.order[i],6:22].astype(float)
            for name,w in [('binned',x),('binned_10pct_noise',x+rng.standard_normal(x.shape)*np.std(x)*.1)]:
                first,p=approximate(w,range(1,5))
                row(name,first,p)
    OUT.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(out).to_csv(OUT/(g+'.csv'),index=False)
    print(g,len(raw.key),len(out),flush=True)


def summary(groups=(*LCD,'BS')):
    rows=[]
    d=pd.concat([pd.read_csv(OUT/(g+'.csv')) for g in groups],ignore_index=True)
    for g in list(groups)+['LCD']:
        for m,r in d[d.g.isin(LCD) if g=='LCD' else d.g==g].groupby('method'):
            a=r.groupby(['g','person']).fractional.mean()
            t=int(r.timing_hit.sum()) if m=='Cz_exact' else np.nan
            rows.append(dict(g=g,method=m,persons=len(a),n=len(r),
                  origin_calls=r.origin_available.sum(),origins=r.origin_hit.sum(),
                  paths=r.path_available.sum(),complete=r.full_hit.sum(),aligned=t,
                  command_hits=r.command.sum(),logged_first_hits=r.original_hit.sum(),
                  **interval(a.to_numpy(),idx(g,a.index.get_level_values('g'),seed=379))))
    tab(379,'reconstruction',rows)


if __name__=='__main__':
    import sys
    for g in sys.argv[1:]:
        if g=='summary':summary()
        else:score(g)
