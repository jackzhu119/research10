"""Matched displays with two unknown commands. S283 algebra.

For a known array B with one binary column b_j per possible instruction and
matched flash rows, consider noiseless feature representations

     X_r = A + H C_r + b_{j_r} h^T,     r = 1,2.

A is an arbitrary per-row effect shared by visits, H indicates nuisance groups,
C_r allows separate arbitrary shifts per group and visit, and h != 0 is a fixed
oriented response (its sign is meaningful). Use the same retained rows in
both visits. Project off H and difference: P(X_1-X_2) = P(b_i-b_j) h^T.
Conversely if two pairs give the same projected difference, their unprojected
differences differ by H times a vector. Adjust A to align visit 1 and C_2 to
align visit 2. Thus projected directed differences index the observational
equivalence classes. This uses neither measured command as a reference. A
fixed nonzero known h suffices. With an unknown positive scale the rays of
the differences would need to be distinguished. With unknown sign the
order is ambiguous. Nonadditive, time-shifted or visit-specific responses
need not be invariant.

All equal-command pairs give the same zero vector. Every unequal pair is
recoverable exactly iff all ordered nonzero differences are distinct and
no two columns differ only by a group shift. In additive combinatorics this
is the Sidon property of the projected columns. For more than two aligned
visits, once one nonzero difference is uniquely decoded, its first endpoint
and each contrast to that endpoint identify every remaining command. When
all commands coincide the absolute command remains unidentified. For a
specific schedule, no common-mode nuisance estimator can beat the uniform
prior ceiling (# distinct projected differences)/K^2 on the two-visit task.
For a nonuniform prior sum the largest prior mass in each class instead.
This ceiling is for invariance to ARBITRARY A, not all possible algorithms.

Exact integer test: subtract the first row in each group. The kernel is the
same as the orthogonal projection and no rounding of ratios is needed.
Metric for corruptions: for two raw differences, find the Hamming distance
after optimizing arbitrary group constants. In each group the best shift
matches the mode. The smallest such distance between distinct quotient
classes is d. Up to floor((d-1)/2) arbitrarily changed flash rows are then
uniquely correctable and d erasures can destroy worst-case identifiability.
"""
from collections import Counter,defaultdict
import json,sys
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
from speller_native import ROOT,LLP,MIX

def matrix(m,g):
    a=np.asarray(g)
    if not len(a)or len(a)!=len(m) or set(a)!={21,22}:raise ValueError('invalid two-group design')
    ids=[j for j in range(1,100)if any(w>>(j-1)&1 for w,h in zip(m,g)if h==21)]
    B=np.array([[w>>(i-1)&1 for i in ids]for w in m],dtype=np.int8)
    return B,np.array(ids,dtype=int)

def design(base):
    """One lookup per position. No choice fields selected."""
    p=Path(base)/'s282native'/'designs.json'
    unique=defaultdict(set)
    for r in json.loads(p.read_bytes()):
        i=(7*r['run']+r['unit'])%50
        unique[i].add((tuple(r['mask']),tuple(r['group'])))
    assert sorted(unique)==list(range(50))and all(len(v)==1 for v in unique.values())
    out={}
    for j in unique:
        m,g=next(iter(unique[j]))
        b,ids=matrix(m,g)
        assert b.shape==(68,32)and len(ids)==32
        assert (b[np.array(g)==21].sum(axis=0)==12).all()
        assert (b[np.array(g)==22].sum(axis=0)==4).all()
        out[j]=b,np.array(g),ids
    assert len(set(tuple(ids)for b,g,ids in out.values()))==1
    return out

def residual(x,g,first=False):
    """Zero each group's first row (exact key) or subtract its mean (metric)."""
    x=np.asarray(x);g=np.asarray(g)
    if g.ndim!=1 or len(g)!=len(x):raise ValueError
    y=x.astype(np.int64 if first and x.dtype.kind in 'ibu'else float)
    for group in np.unique(g):
        m=g==group
        y[m]-=y[m][0] if first else y[m].mean(axis=0)
    return y

def directed(b):
    x=np.asarray(b)
    if x.ndim!=2:raise ValueError
    if x.dtype.kind in 'bu':x=x.astype('i8')
    return (x[:,:,None]-x[:,None,:]).reshape(len(b),x.shape[1]**2).T

def classes(b,g):
    z=directed(residual(b,g,True))
    return np.unique(z,axis=0,return_inverse=True,return_counts=True)[1:]

def prefix_table(b,g):
    """Refine exact equivalence classes as each row is appended."""
    k=b.shape[1];n=k*k
    z=directed(residual(b,g,True))
    # Per column of z in [-2,2], refine the previous partition.
    ids=np.zeros(n,dtype=int)
    non_diag=np.flatnonzero(~np.eye(k,dtype=bool).ravel())
    horizon=np.zeros(n,dtype=int);out=[]
    for t,v in enumerate(z.T,1):
        ids,counts=np.unique(5*ids+(v+2),return_inverse=True,return_counts=True)[1:]
        solved=counts[ids]==1
        horizon[solved&(horizon==0)]=t
        out.append(dict(flashes=t,classes=len(counts),distinct_pairs=len(non_diag),
               solved=int(solved[non_diag].sum()),ties_with_equal=int(counts[ids[0]]-k),
               largest_class=int(counts.max()),uniform_ceiling=len(counts)/n))
    return out,horizon[non_diag]

def hamming(a,b,g):
    x=np.asarray(a).astype('i8')-np.asarray(b)
    return sum(len(w)-max(Counter(w).values())for w in (x[g==v]for v in np.unique(g)))

def hamming_certificate(b,g):
    """Group size <=64. Count residual matches by bit masks for {-2,-1,0,1,2}."""
    assert set(np.unique(b))<={0,1}
    z=directed(b.astype('i8'))
    ids,_=classes(b,g)
    reps=np.unique(ids,return_index=True)[1]
    if len(reps)<2:return 0,0
    z=z[reps]
    types=[]
    for q in np.unique(g):
        a=z[:,g==q];length=a.shape[1]
        if length>64:raise ValueError('split the data into smaller binary words')
        weights=np.left_shift(np.uint64(1),np.arange(length,dtype='u8'))
        types.append((length,*[(a==j).astype('u8')@weights for j in (-1,0,1)]))
    dmin=len(g)+1;count=0
    for start in range(0,len(z),128):
        stop=min(len(z),start+128)
        rows=np.arange(start,stop)[:,None];cols=np.arange(stop)[None,:]
        md=0
        for length,m,o,p in types:
            w0=(m[rows]&m[cols])|(p[rows]&p[cols])|(o[rows]&o[cols])
            w1=(p[rows]&o[cols])|(o[rows]&m[cols])
            w2=(o[rows]&p[cols])|(m[rows]&o[cols])
            w3=p[rows]&m[cols];w4=m[rows]&p[cols]
            md=md+length-np.maximum.reduce([np.bitwise_count(x)for x in (w0,w1,w2,w3,w4)])
        a=md[rows>cols]
        if not len(a):continue
        p=int(a.min())
        if p<dmin:dmin=p;count=0
        if p==dmin:count+=int((a==p).sum())
    return dmin,count

def study(base):
    book=design(base)
    profile=[];audit=[];gaps=[]
    for i,(b,g,_)in sorted(book.items()):
        p,h=prefix_table(b,g)
        ix,s=classes(b,g)
        assert len(s)==p[-1]['classes']
        d,c=hamming_certificate(b,g)
        x=directed(residual(b,g))
        x=x[np.unique(ix,return_index=True)[1]]
        q=np.sum(x*x,axis=1)
        D=q[:,None]+q[None,:]-2*(x@x.T)
        np.fill_diagonal(D,np.inf)
        profile.extend(dict(design=i,**u)for u in p)
        audit.append(dict(design=i,classes=len(s),solved=int((h>0).sum()),never=int((h==0).sum()),
              median_first=np.median(h[h>0]),max_first=max(h)if min(h)>0 else np.nan,
              min_squared_distance=D.min(),min_row_distance=d,pairs_at_min=c,correctable=(d-1)//2,
              nonzero_tied_to_equality=p[-1]['ties_with_equal']))
        gaps.append(h)
    out=ROOT/'results/S283';out.mkdir(exist_ok=True)
    df=pd.DataFrame(profile)
    df.to_csv(out/'prefix.csv',index=False)
    pd.DataFrame(audit).to_csv(out/'geometry.csv',index=False)
    h=np.concatenate(gaps);q=df.groupby('flashes').agg(classes_min=('classes','min'),classes_max=('classes','max'),
        min_solved=('solved','min'),max_solved=('solved','max'),solved=('solved','sum'),
        total=('distinct_pairs','sum'),uniform_ceiling=('uniform_ceiling','mean')).reset_index()
    q.to_csv(out/'horizons.csv',index=False)
    print('pairs, solved, horizons',len(h),sum(h>0),np.percentile(h[h>0],[0,25,50,75,95,100]))
    print(q[q.flashes.isin([17,34,68])].to_string(index=False))
    print(pd.DataFrame(audit).agg({'min_squared_distance':'min','min_row_distance':'min','correctable':'min'}))

if __name__=='__main__':study(Path(sys.argv[1]))
