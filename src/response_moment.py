"""S287b. Estimate response filters from the signal and admissible codes alone.

This entry point does not use any actual chosen codes. A sign anchor is
necessary for a named directed prediction. Here it is a positive 250-550 ms
central-parietal scalp voltage, which is only an assumption.
"""
from dataclasses import dataclass
import sys
from pathlib import Path
import numpy as np
import scipy.linalg as la
from sklearn.covariance import oas
from response_pairs import anchor,read,METHODS,P

@dataclass(frozen=True)
class Axis:
    vector:np.ndarray
    eigenvalue:float
    second:float
    polarity:float

def leading(S,C,a):
    """Unit covariance norm. Orient the induced pattern, not the filter."""
    S=.5*(S+S.T);l,v=la.eigh(S,C)
    u=v[:,-1];p=a@(C@u)
    u=u if p>=0 else -u
    np.testing.assert_allclose(S@u,l[-1]*(C@u),rtol=1.e-6,atol=1.e-7)
    np.testing.assert_allclose(u@C@u,1.,rtol=1.e-7,atol=1.e-7)
    return Axis(u,l[-1],l[-2],abs(p)/np.sqrt(a@C@a))

def fit(pairs,design,prior):
    if not len(pairs) or prior.ndim!=1:raise ValueError('no sample or anchor')
    x=np.stack([u.x-u.z for u in pairs])
    assert x.shape[-1]==len(prior) and np.isfinite(x).all()
    C,s=oas(x.reshape(-1,len(prior)),assume_centered=True)
    out={}
    for k in METHODS:
        # Use chunks to limit memory. The denominator is common even
        # if some designs have an exactly zero contrast.
        S=np.zeros_like(C)
        for i in range(0,len(pairs),24):
            y=x[i:i+24]
            weights=np.stack([design[u.display].kernel[k]for u in pairs[i:i+24]])
            S+=(y.transpose(0,2,1)@weights@y).sum(0)
        out[k]=leading(S/len(x),C,prior)
    return C,s,out

def estimate(base,source):
    if source not in ('spell17','rsvp1'):raise ValueError('not a training source')
    _,pairs,info=read(base,source)
    C,s,axes=fit(pairs,info,anchor())
    d=base/'s287fits';d.mkdir(exist_ok=True)
    path=d/(source+'.npz')
    np.savez_compressed(path,covariance=C,shrink=s,
        **{k:v.vector for k,v in axes.items()},
        **{k+'_info':np.array([v.eigenvalue,v.second,v.polarity])for k,v in axes.items()})
    with np.load(path,allow_pickle=False)as z:
        for k,axis in axes.items():
            np.testing.assert_array_equal(z[k],axis.vector)
            print(source,k,np.round(z[k+'_info'],6),flush=True)
if __name__=='__main__':estimate(Path(sys.argv[1]),sys.argv[2])
