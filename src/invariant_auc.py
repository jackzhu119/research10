"""S514. Maximum comparison mass with static neutrality and no additive distortion.

Within each comparison, roles are fixed (one positive, one negative). Scores
may be arbitrary at the observation level. For fixed finite shifts b[i],
an AUC improvement is possible only if b[i]>b[j]. Conversely, take all
negative scores zero and every positive score just below zero, by less
than the smallest nonzero gap in b. Every positively shifted comparison
improves from 0 to 1 and none falls. Reversing the tiny margin attains the
other extremum. This is a worst-case construction, not a trained predictor.

For arbitrary deterministic scores on *states*, neutrality requires symmetric
weights by swapping adjacent ranks. So the maximal downweighted mass is the
sum of V=min(W,W.T). On any symmetric submatrix the worst absolute distortion
is exactly half the fraction of mass between distinct shift levels. T is the
total V mass within equal levels divided by sum(W). Keeping mass r<=sum(V)/
sum(W) therefore has lower bound max(0,1-T/r)/2. Keep equal levels first and
then any symmetric fraction of the rest to attain it. This also works for all
finite shifts with a fixed partition of common levels, where the worst-case
set includes an injective assignment to levels.

AUC is evaluated AFTER prediction. These comparison weights are never fed
back into a fitted model. They do not protect against arbitrary interactions,
within-packet changes to a state score, or reuse of these outcomes in training.
"""
import numpy as np
from reciprocal_auc import design,reciprocal,_square


def _vector(z,n):
    a=np.asarray(z)
    if a.ndim!=1 or len(a)!=n or a.dtype.kind not in 'iufU' or (a.dtype.kind=='f'and not np.isfinite(a).all()):
        raise ValueError('one ordered finite level per state')
    return a


def worst(W,levels):
    w=_square(W)
    b=_vector(levels,len(w))
    pos=b[:,None]>b[None,:]
    return float(w[pos].sum()/w.sum()),float(w[pos.T].sum()/w.sum())


def plans(W,levels):
    w=_square(W)
    b=_vector(levels,len(w))
    same=b[:,None]==b[None,:]
    v=reciprocal(w)[0]
    return dict(original=w,reciprocal=v,equal_levels=w*same,protected=v*same)


def frontier(W,levels,retention):
    if not np.isfinite(retention)or not 0<retention<=1:raise ValueError('positive retention <= 1 required')
    p=plans(W,levels)
    mass=p['original'].sum()
    v=p['reciprocal']
    z=p['protected']
    R=v.sum()/mass
    T=z.sum()/mass
    if retention>R:raise ValueError('nonneutral retention')
    if retention<=T:b=z*(retention/T)
    else:b=z+(v-z)*((retention-T)/(R-T))
    return b,max(0.,1.-T/retention)/2


def _measure(packets,coords,name,scale):
    score=0.;accepted=0;mass=0.;pairs=0;pos=0;neg=0
    for (y0,x,out),(y,i,j,D)in zip(packets,coords):
        z=np.asarray(out[name],float)
        if z.shape!=y.shape or np.any(np.isnan(z)):raise ValueError('invalid held forecasts')
        a=z[y,None];b=z[None,~y]
        u=scale[i[:,None],j[None,:]]/D
        selected=u>0
        accepted+=int(selected.any())
        pos+=int(np.sum(selected.any(1)));neg+=int(np.sum(selected.any(0)))
        pairs+=int(selected.sum())
        mass+=u.sum()
        score+=np.sum(u*((a>b)+.5*(a==b)))
    return dict(auc=float(score/mass)if mass else None,covered=accepted,pairs=pairs,
             positives=pos,negatives=neg,mass=float(mass/len(packets)))


def evaluate(packets,mapping):
    """Use a fixed level map from calibration or other donors. Exact equality only.

    Data are (binary labels, observable state per event, score dictionary).
    Packets contribute equal starting weights. Every score uses the same mask.
    """
    rows=list(packets)
    state,W,coords=design(rows)
    try:levels=[mapping[v]for v in state]
    except KeyError as e:raise ValueError('state has no preassigned level')from e
    keys=sorted(rows[0][2])
    if not keys or any(sorted(s)!=keys for _,_,s in rows):raise ValueError('aligned models required')
    results={}
    for method,M in plans(W,levels).items():
        scale=np.divide(M,W,out=np.zeros_like(M),where=W>0)
        if M.sum():
            up,down=worst(M,levels)
            static=max(0.,1-reciprocal(M)[2])/2
            # Static excess bound is attained for acyclic weight imbalance.
        else:up=down=static=None
        result=dict(states=len(state),levels=len(set(levels)),mass=float(M.sum()/W.sum()),up=up,down=down,
                    static_bound=static,packets=len(rows))
        scores={}
        for name in keys:
            a=_measure(rows,coords,name,scale)
            scores[name]=a.pop('auc')
            if abs(a['mass']-result['mass'])>1.e-12:raise ArithmeticError('mass')
            result.update(a)
        result['auc']=scores
        results[method]=result
    return state,W,results
