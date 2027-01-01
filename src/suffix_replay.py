"""Paired suffix perturbations, without outcome labels.

A counterexample invalidates prefix invariance when all information that
was allowed at prediction time is identical. A finite collection of pairs
cannot certify an arbitrary decoder. A known planned duration is distinct
from a stop realized after prediction.
"""
import numpy as np
from evidence_rotation import split_max


def compare(original,alternatives):
    p=np.asarray(original);a=np.asarray(alternatives)
    if (p.ndim!=1 or len(p)<2 or a.ndim!=2 or a.shape[1]!=len(p)or
         p.dtype.kind not in 'fiub' or a.dtype.kind not in 'fiub'):
        raise ValueError('Expected one baseline and zero or more alternatives, in the same order')
    q=np.vstack([p,a]).astype(float)
    if not np.isfinite(q).all()or q.min()<0 or not np.allclose(q.sum(1),1.,atol=1.e-11,rtol=0):
        raise ValueError('Expected probability vectors')
    d=np.abs(q[1:]-q[0])
    changed=d.max(1)>1.e-12
    shift=d.sum(1)*.5
    return dict(testable=bool(len(a)),alternatives=len(a),different=int(changed.sum()),
         witness=bool(changed.any()),mean_tv=shift.mean()if len(a)else None,
         max_tv=shift.max()if len(a)else None)


def predictions(display,step,deadline,ends,current,beta,extra=None,hz=256):
    """Replay a clock probe and permitted controls on regular display ticks.

    ends contains exclusive display counts, all after the deadline. Time
    starts at sample 0. Masks after each end are inaccessible by definition.
    The chronological control always uses the deadline as its clock origin
    for the latest completed (800 ms) response. It never reads the end.
    """
    m=np.asarray(display);x=np.asarray(current);u=np.asarray(ends)
    if (m.ndim!=2 or m.shape[1]<2 or x.shape!=(m.shape[1],)
        or m.dtype.kind not in 'fiub' or not np.isin(m,[0,1]).all()or not m.any(1).all()
        or x.dtype.kind not in 'fiu' or not np.isfinite(x).all()or
        not all(isinstance(a,(int,np.integer))and a>0 for a in (step,deadline,hz))or
        u.dtype.kind not in 'iu' or u.ndim!=1 or not len(u) or u.max()>len(m)or u.min()*step<=deadline
        or not np.isscalar(beta) or not np.isfinite(beta)):
        raise ValueError('Use binary displays and strictly post-decision truncations')
    width=(4*hz+4)//5
    idx=(deadline-width)//step
    if idx<0:raise ValueError('No completed control response')
    # The deliberately endpoint-exposed comparator reads the hidden end.
    j=u.astype(int)-(width+step-1)//step
    choices=dict(exposed=split_max(x+beta*m[j]))
    base=dict(current=x,cut=x+beta*m[idx])
    if extra is not None:
        z=np.asarray(extra)
        if z.shape!=x.shape or z.dtype.kind not in 'ifu'or not np.isfinite(z).all():
            raise ValueError('Side information must be fixed across continuations')
        base['assisted']=x+z
    for name,score in base.items():
        choices[name]=np.tile(split_max(score),(len(u),1))
    return choices
