"""Study H, compare real EEG alignment with matched rotations.
The circular reference preserves gaze and exposure, not closed-loop causality.
"""
import numpy as np


def split_max(x):
    a=np.asarray(x)
    if a.ndim<1 or not a.size or a.dtype.kind not in 'iuf' or not np.isfinite(a).all():
        raise ValueError("Finite scores over options required")
    best=a>=a.max(-1,keepdims=True)-1e-12
    return best/best.sum(-1,keepdims=True)


def path_and_rotation(s,m,q):
    """Every causal prefix and mean assignment under every cyclic offset."""
    s,m,q=[np.asarray(a)for a in (s,m,q)]
    if (s.ndim!=1 or not len(s) or m.ndim!=2 or q.ndim!=1 or m.shape!=(len(s),len(q))
         or len(q)<2 or any(z.dtype.kind not in 'iuf' for z in (s,q))
         or not np.isfinite(q).all()or not np.isfinite(s).all()
         or m.dtype.kind not in 'biuf' or not np.isin(m,[0,1]).all()or not m.any(1).all()):
        raise ValueError("One score per flash, binary memberships and a pre-flash prior required")
    grid=np.arange(len(s))
    aligned=(m*s[:,None]).cumsum(axis=0,dtype=float)
    rot=s[(grid[None,:]-grid[:,None])%len(s)].astype(float)@m.astype(float)
    np.testing.assert_allclose(rot[0],aligned[-1],rtol=1.e-10,atol=1.e-11)
    rot[0]=aligned[-1]
    prefix=np.stack([split_max(x)for x in (aligned,aligned+q)])
    reference=np.stack([split_max(x)for x in (rot,rot+q)])
    return prefix,reference.mean(1)
