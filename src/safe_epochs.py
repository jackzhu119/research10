"""Construct and audit group-based folds from an unlabeled overlap graph.

This protects the links it can actually see. Known source blocks, repeated
participants and continuous filtering can require coarser splits. A graph
with no detectable links does not establish independence. Include all
credible links for split safety, even if time offsets are inconsistent.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def endpoints(n,links):
    a=np.asarray(links)
    if not isinstance(n,(int,np.integer)) or n<1 or a.ndim!=2 or a.shape[1] not in (2,3) or a.dtype.kind not in 'iu':
        raise ValueError('expected (events, edge table)')
    i,j=a[:,:2].T
    if np.any((i<0)|(i>=n)|(j<0)|(j>=n)|(i==j)):
        raise ValueError('endpoints out of range')
    return i,j


def group(n,links):
    i,j=endpoints(n,links)
    m=csr_matrix((np.ones(len(i),bool),(i,j)),shape=(n,n))
    return connected_components(m,directed=False,return_labels=True)[1]


def allocate(c,folds=5,seed=0):
    """Largest component first on the least loaded fold. No outcome labels."""
    z=np.asarray(c)
    if z.ndim!=1 or z.dtype.kind not in 'iuU' or not isinstance(folds,(int,np.integer)) or folds<2:
        raise ValueError('group IDs and integer fold count >=2 required')
    _,idx,count=np.unique(z,return_inverse=True,return_counts=True)
    if len(count)<folds:raise ValueError('too few independent components for the requested split')
    rng=np.random.default_rng(seed)
    order=np.lexsort((rng.permutation(len(count)),-count))
    loads=np.zeros(folds,dtype=int)
    label=np.empty(len(count),dtype=int)
    for k in order:
        m=int(rng.choice(np.flatnonzero(loads==loads.min())))
        label[k]=m
        loads[m]+=count[k]
    return label[idx.ravel()]


def split(n,links,folds=5,seed=0):
    """One fold ID for every row. No connected pair traverses folds."""
    c=group(n,links)
    part=allocate(c,folds,seed)
    i,j=endpoints(n,links)
    if np.any(part[i]!=part[j]):raise ArithmeticError('cross-component split')
    return part


def audit(part,links):
    """Count direct contamination and training size after direct purge."""
    p=np.asarray(part)
    if p.ndim!=1 or p.dtype.kind not in 'iuU' or np.unique(p).size<2:
        raise ValueError('multiple held folds required')
    i,j=endpoints(len(p),links)
    seen=np.zeros(len(p),bool)
    crossing=p[i]!=p[j]
    seen[i[crossing]]=True;seen[j[crossing]]=True
    lost=0
    for level in np.unique(p):
        held=p==level
        drop=np.zeros(len(p),bool)
        drop[i[held[j]]]=True
        drop[j[held[i]]]=True
        lost+=int((drop&~held).sum())
    total=(np.unique(p).size-1)*len(p)
    return dict(windows=len(p),edges=len(i),crossing=int(crossing.sum()),exposed=int(seen.sum()),
                planned=total,kept=total-lost,retention=1.-lost/total)
