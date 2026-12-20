"""An exact finite search over ternary directions within a learned two-dimensional subspace."""
from itertools import product,permutations
import numpy as np
from inverse_projection import score

def directions(w):
    """Each vector in the span is uniquely specified on any independent pair of columns."""
    w=np.asarray(w)
    if w.ndim!=2 or len(w)!=2 or not np.isin(w,[-1,0,1]).all():raise ValueError('Expected two ternary rows')
    a,b=w.astype(np.int64)
    det=a[:,None]*b[None,:]-b[:,None]*a[None,:]
    pv=np.argwhere(np.triu(det!=0,1))
    if len(pv)==0:return None
    i,j=pv[0]
    den=det[i,j]
    # Solve [a_i b_i; a_j b_j] c = [first second]. Exact integer arithmetic.
    result=[]
    for first,second in product((-1,0,1),repeat=2):
        if first<0 or (first==0 and second<=0):continue
        val=(b[j]*first-b[i]*second)*a+(a[i]*second-a[j]*first)*b
        if not np.isin(val,[-den,0,den]).all():continue
        v=val//den
        sign=v[np.flatnonzero(v)[0]]
        result.append(v*sign)
    out=np.array(result)
    assert 2<=len(out)<=4 and np.all(np.abs(out)<=1)
    return out

def basis(data,w):
    rows=directions(w)
    prior=score(data,w)
    if rows is None:return w,dict(rank=1,choices=0,prior=prior,best=prior)
    vals=[]
    for i,j in permutations(range(len(rows)),2):
        m=rows[[i,j]]
        vals.append((score(data,m),m))
    best,v=min(vals,key=lambda row:row[0])
    assert best<=prior+1e-10
    if prior<=best:v=w;best=prior
    return v,dict(rank=2,choices=len(vals),prior=prior,best=best)

def contains(w,truth):
    rows=directions(w)
    return rows is not None and all(any(np.array_equal(z,q) or np.array_equal(z,-q) for z in rows) for q in truth)
