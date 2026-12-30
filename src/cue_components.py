"""Decompose paired, equally weighted cue risks into level and direction.
Input probabilities are ordered as requested Left, requested Right.
This is an audit on past labelled trials. It does not classify EEG.
"""
import numpy as np
from quiet_risk import brier


def coordinates(x):
    x=np.asarray(x,dtype=float)
    if (x.shape[-1:]!=(2,) or not np.isfinite(x).all()or
          (x<0).any()or(x>1).any()):
        raise ValueError('Need valid probabilities in L,R order')
    return np.stack((x.mean(-1),(x[...,0]-x[...,1])/2),axis=-1)


def decompose(forecast,actual):
    """Return squared errors in [balanced error, half cue gap] order."""
    p=np.asarray(forecast,float);e=np.asarray(actual,float)
    components=(coordinates(p)-coordinates(e))**2
    noise=np.mean(e*(1-e),axis=-1)
    total=brier(p,e).mean(axis=-1)
    if not np.allclose(components.sum(-1)+noise,total,atol=2.e-15,rtol=0):
        raise ArithmeticError('Unexpected risk identity failure')
    return components


def compare(proposed,reference,actual):
    """Positive values favour proposed. Sum is reduction in balanced Brier."""
    return decompose(reference,actual)-decompose(proposed,actual)
