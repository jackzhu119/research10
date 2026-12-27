"""Prospective calibration with uniform targets conditional on the display schedule.

Inputs are sets for target-present inquiries. Never apply generated labels to
recorded EEG. Keep the independent draw, prompt, feedback and any same-run
labels out of a schedule-only evaluation. No cryptographic secrecy assumed.
"""
import numpy as np


def _matrix(panels,k):
    a=np.asarray(panels)
    if not isinstance(k,(int,np.integer))or k<2 or a.ndim!=2 or a.dtype.kind not in 'iu':
        raise ValueError('integer alphabet and integer panel rows required')
    n,m=a.shape
    if not n or not 2<=m<=k or np.min(a)<0 or np.max(a)>=k or np.any(np.diff(np.sort(a.astype(int)))==0):
        raise ValueError('each panel needs distinct, in-range symbols')
    return a.astype(int)


def _matching(graph):
    """One perfect matching by alternating paths in a regular multigraph."""
    n=len(graph)
    owned=[-1]*n
    match=[-1]*n
    for root in range(n):
        parent=[-1]*n
        stack=[root];col=-1
        for i in stack:
            for j in graph[i]:
                if parent[j]!=-1:continue
                parent[j]=i
                if owned[j]<0:
                    col=j;break
                stack.append(owned[j])
            if col!=-1:break
        if col<0:raise ValueError('no perfect matching')
        while col!=-1:
            row=parent[col]
            owned[col]=row
            col,match[row]=match[row],col
    return match


def decompose(panels,k,rng):
    """Return m equally probable columns, one assignment per column.

    Split symbol j of degree d_j into floor(d_j/m) whole copies and a
    possible partial copy. Add dummy rows for missing degree. Hall's theorem
    applies to every nonempty regular residual graph. Each complete copy is
    visited once per color by a real row, each partial one at most once.
    Hence each column has floor(d_j/m) or ceil(d_j/m) occurrences of j.
    Uniform row marginals require expected load d_j/m. A requested interval
    of integer counts per symbol is feasible iff it contains that mean.
    """
    p=_matrix(panels,k)
    n,m=p.shape
    alphabet=[]
    copies=[[]for j in range(k)]
    for i,row in enumerate(p):
        for v in row:copies[v].append(i)
    graph=[[]for _ in range(n)]
    missing=[]
    for v,c in enumerate(copies):
        rng.shuffle(c)
        for first in range(0,len(c),m):
            j=len(alphabet)
            alphabet.append(v)
            block=c[first:first+m]
            for i in block:graph[i].append(j)
            missing.extend([j]*(m-len(block)))
    assert len(missing)==(len(alphabet)-n)*m
    rng.shuffle(missing)
    for i in range(0,len(missing),m):graph.append(missing[i:i+m])
    for row in graph:rng.shuffle(row)
    y=np.empty((n,m),int)
    for color in range(m):
        b=_matching(graph)
        for i,j in enumerate(b):
            graph[i].remove(j)
            if i<n:y[i,color]=alphabet[j]
    check(p,y,k)
    return y


def check(panels,assignments,k):
    p=_matrix(panels,k)
    a=_matrix(assignments,k)
    if not np.array_equal(np.sort(p,axis=1),np.sort(a,axis=1)):raise ValueError('row coverage')
    n,m=p.shape
    loads=np.stack([np.bincount(t,minlength=k)for t in a.T])
    d=np.bincount(p.ravel(),minlength=k)
    if np.any(loads<d//m)or np.any(loads>(d+m-1)//m):raise ValueError('symbol imbalance')
    return d,loads


def slots(panels,assignments):
    """For every assignment count how often each possible time position is requested."""
    p=np.asarray(panels);a=np.asarray(assignments)
    if p.shape!=a.shape:raise ValueError('shape')
    x=p[:,:,None]==a[:,None,:]
    if not (np.all(x.sum(1)==1)and np.all(x.sum(2)==1)):raise ValueError('non-permutation')
    return x.sum(0)


def place(assignments,rng):
    """Choose slot order before drawing an assignment. Preserves every set."""
    a=np.asarray(assignments)
    n,m=a.shape
    base=rng.permutation(m)
    shifts=rng.permutation(np.arange(n)%m)
    order=rng.permutation(m)[(base[None,:]+shifts[:,None])%m]
    p=np.empty_like(a)
    p[np.arange(n)[:,None],order]=a
    count=slots(p,a)
    if not np.all((count>=n//m)&(count<=(n+m-1)//m)):raise AssertionError('slot balance')
    return p


def panels_balanced(n,m,k,rng):
    if not (n>=1 and k>=m>=2):raise ValueError('panel dimensions')
    if k%m==0:
        per=k//m
        blocks=[rng.permutation(k).reshape(per,m)for _ in range((n+per-1)//per)]
        return np.vstack(blocks)[:n][rng.permutation(n)]
    # For non-divisible sizes, shuffle the alphabet once per complete cycle.
    from math import gcd
    count=k//gcd(k,m)
    parts=[]
    for i in range(0,n,count):
        rows=min(count,n-i)
        parts.append(rng.permutation(k)[np.arange(rows*m)%k].reshape(rows,m))
    return np.vstack(parts)[rng.permutation(n)]


def prospective(K,m,positive,absent,rng):
    """Visible sets, predeclared presence and assignment table, without selecting any answers."""
    if absent<0 or (absent and K==m):raise ValueError('an absent prompt needs an undisplayed symbol')
    x=panels_balanced(positive,m,K,rng)
    a=decompose(x,K,rng)
    p=place(a,rng)
    if absent:
        extra=np.array([rng.choice(K,size=m,replace=False)for _ in range(absent)])
        p=np.vstack([p,extra]);a=np.vstack([a,np.full_like(extra,-1)])
    ix=rng.permutation(len(p))
    return p[ix],ix<positive,a[ix]


def draw(presentations,present,table,K,rng):
    """Draw one column uniformly with a fresh RNG, then issue any absent prompts."""
    p=_matrix(presentations,K);a=np.asarray(table)
    ok=np.asarray(present)
    if a.shape!=p.shape or ok.dtype!=bool or ok.shape!=(len(p),):raise ValueError('bad presence')
    check(p[ok],a[ok],K)
    if np.any(a[~ok]!=-1):raise ValueError('absent rows must be -1')
    y=a[:,rng.integers(p.shape[1])].copy()
    for j in np.flatnonzero(~ok):
        choices=np.setdiff1d(np.arange(K),p[j])
        if not len(choices):raise ValueError('no possible absent prompt')
        y[j]=rng.choice(choices)
    return y
