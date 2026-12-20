"""S86. Necessary and sufficient distance sets for 1D early passage.
No observed directions, given speed or cutoff optimization in these functions.
"""
import numpy as np

def bounds(x):
    v=np.asarray(x,float)
    if v.ndim!=1 or not len(v) or not np.isfinite(v).all():raise ValueError('Need a finite 1D trial')
    path=v.cumsum()
    return np.max(np.abs(path[:-1]),initial=0.),abs(path[-1]),int(1+(path[-1]<0))

def intersection(z,run):
    """Number of feasible pairs and opportunities within and between runs."""
    lo,hi=np.asarray(z,float).T
    group=np.asarray(run)
    if group.shape!=lo.shape:raise ValueError('Bad run array')
    i,j=np.triu_indices(len(lo),1)
    feasible=np.maximum(lo[i],lo[j])<np.minimum(hi[i],hi[j])
    same=group[i]==group[j]
    return int((feasible&same).sum()),int(same.sum()),int((feasible&~same).sum()),int((~same).sum())
