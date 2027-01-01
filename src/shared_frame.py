"""Cross-study design of a shared three-contact frame for one bipolar lead.

The learner takes individual historical calibration utilities on each pair.
For each candidate set of three sites, maximize per person before averaging.
Equally weight studies and within study weight people, then directions.
Always leave out the entire study being measured, including related sessions.
The recipient must have all three sites at setup, then uses just a pair.
The physical feasibility of an acquisition must be verified independently.
"""
from itertools import combinations
import numpy as np

EPS=1.e-12
SITES=('CZ','P3','PZ','P4')
PAIRS=tuple(combinations(range(4),2))
FRAMES=tuple(combinations(range(4),3))
EDGES=np.array([[PAIRS.index(t)for t in combinations(s,2)]for s in FRAMES])


def label(idx):
    return '-'.join(SITES[i]for i in idx)


def panel_order(src,pairs):
    """Reindex any complete source by the six shared pair names.

    Only for direction-invariant pair utility, never use to flip a waveform.
    """
    src=tuple(src)
    a=np.asarray(pairs)
    if (not set(SITES).issubset(src) or len(set(src))!=len(src)
        or a.ndim!=2 or a.shape[1]!=2 or a.dtype.kind not in 'ui'
        or len(a)==0 or a.min()<0 or a.max()>=len(src) or (a[:,0]==a[:,1]).any()):
        raise ValueError('Invalid physical pair list or missing frame sites')
    order=[frozenset((src[i],src[j]))for i,j in a]
    if len(set(order))!=len(order):raise ValueError('Duplicate pair')
    return np.array([order.index(frozenset((SITES[i],SITES[j])))for i,j in PAIRS])


def valid(values):
    a=np.asarray(values,dtype=float)
    if (a.ndim!=3 or not a.size or a.shape[2]!=6 or not np.isfinite(a).all()
        or a.min()<0 or a.max()>1):
        raise ValueError('Need finite AUC by direction, person and six site pairs')
    return a


def first(a):
    return int(np.flatnonzero(a>=a.max()-EPS)[0])


def learn(sources):
    """Fit with donor estimates alone. No access to recipient observations."""
    if not sources:raise ValueError('Missing external studies')
    p=[];f=[]
    for x in sources:
        v=valid(x)
        p.append(v.mean((0,1)))
        f.append(v[...,EDGES].max(-1).mean((0,1)))
    a=np.mean(p,0);b=np.mean(f,0)
    j=first(b);k=first(a)
    within=EDGES[j,first(a[EDGES[j]])]
    return dict(frame=j,constant=k,within=int(within),pair_auc=a,frame_auc=b)


def prescribe(utility,frame):
    """Tie-split distribution, selecting among only three observed pairs."""
    if type(frame)not in (int,np.int64) or not 0<=frame<len(FRAMES):
        raise ValueError('Unknown frame')
    x=valid(utility)
    return choose(x[...,EDGES[frame]],EDGES[frame],6)


def choose(x,columns,size):
    allow=x>=x.max(-1,keepdims=True)-EPS
    z=np.zeros((*x.shape[:-1],size))
    z[...,columns]=allow/allow.sum(-1,keepdims=True)
    return z


def from_three(scores,frame):
    """Deployment version, takes only the three within-frame pair utilities.

    Accept a final axis ordered by the three lexicographic pairs of a frame.
    Return tie weights on those same three pairs.
    """
    x=np.asarray(scores,float)
    if (type(frame)not in (int,np.int64)or not 0<=frame<len(FRAMES)
        or not x.ndim or x.shape[-1]!=3 or not x.size or not np.isfinite(x).all()
        or x.max()>1 or x.min()<0):raise ValueError('Incorrect three-site calibration')
    return choose(x,np.arange(3),3)


def assignment(weights,credit):
    """Rows correspond to recipients, columns to donors of the prescription."""
    w,u=map(valid,(weights,credit))
    if w.shape!=u.shape or not np.allclose(w.sum(2),1,atol=1e-12,rtol=0):
        raise ValueError('Incompatible weights and per-lead assessments')
    return np.mean(u@np.swapaxes(w,1,2),axis=0)
