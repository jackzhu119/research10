"""Compare a fixed decoder's quiet outputs with equal-length task checks.
All predictors use only quiet or pilot bits for one person. Suffix labels of
other people are needed to estimate the risk model. No decision is changed.
"""
import numpy as np
from quiet_risk import binary,disagreement,sigmoid,_fit

COLUMNS=('L','R','quiet','votes','cue_balance','own_error','other_error')
MODELS={'side':(0,1),'quiet':(0,1,2),'unlabelled':(0,1,3),
        'labelled':(0,1,4,5,6),'joint':(0,1,4,5,6,2),'both_votes':(0,1,3,2)}


def design(quiet,predicted,cue):
    """Rows refer to requested L, R in that order, 0=L, 1=R.
    Error features have denominator full pilot length, including when
    no cue of one kind was observed. Never impute a missing class rate.
    """
    q,p,y=map(binary,(quiet,predicted,cue))
    if len(q)!=len(p)or len(y)!=len(q):raise ValueError('Unmatched budgets')
    e=np.bincount(y,weights=2.*(p!=y)-1,minlength=2)/len(y)
    return np.column_stack([np.eye(2),2*disagreement(q)-1,2*disagreement(p)-1,
                            2*np.bincount(y,minlength=2)/len(y)-1,e,e[::-1]])


def subset(a,model):
    m=np.asarray(a,float)
    if m.shape[-2:]!=(2,len(COLUMNS)) or not np.isfinite(m).all() or model not in MODELS:
        raise ValueError('Invalid design or model')
    return m[...,list(MODELS[model])]


def fit(donor,errors,model):
    """Equal weighting of people and sides. Moore-Penrose representation
    only when a covariate is redundant in the donor set."""
    x=subset(donor,model)
    y=np.asarray(errors,float)
    if (x.ndim!=3 or not len(x)or y.shape!=x.shape[:2]or not np.isfinite(y).all()
            or y.min()<0 or y.max()>1):raise ValueError('Invalid donor error rates')
    x=x.reshape(-1,x.shape[-1])
    rank=np.linalg.matrix_rank(x)
    if rank<x.shape[1]:
        r=np.linalg.svd(x,full_matrices=False)[2][:rank].T
        return r@_fit(x@r,y.ravel())
    return _fit(x,y.ravel())


def predict(x,model,beta):
    d=subset(x,model);b=np.asarray(beta,float)
    if b.shape!=(d.shape[-1],)or not np.isfinite(b).all():raise ValueError('Invalid weights')
    return sigmoid(d@b)
