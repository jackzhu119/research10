"""S157. Same-lag contrasts without any fitted labels or scores.

Let X_t=m[Y_t]+eps_t with centered equally weighted means and average
squared norm B. With independent random permutations, a pair's expected
squared mean distance is 2B if across packets and 2BK/(K-1) if within.
Stationary independent error adds a lag-dependent constant in expectation.
For each lag we project off the constant with balanced sampling of starts.
The fitted within-minus-between coefficient at the actual origin therefore
has expectation 2B/(K-1). It need not hold in the presence of cross-trial
carryover, repeated fixed orders, cue-dependent noise or periodic artifacts.
"""
import numpy as np

def score(x,k):
    """One stream or batch, [...,time,features]. No crop or length of parent."""
    x=np.asarray(x,float)
    if x.ndim<2 or not np.isfinite(x).all() or k<2:raise ValueError
    n=x.shape[-2];m=(n-k+1)//k*k
    if m<k:raise ValueError
    result=np.zeros(x.shape[:-2]+(k,))
    den=0.
    # Candidate d first starts at d (previous partial group valid).
    pos=(np.arange(m)[:,None]-np.arange(k)[None,:])%k
    for lag in range(1,k):
        delta=x[...,:m,:]-x[...,lag:m+lag,:]
        dis=np.sum(delta*delta,axis=-1)
        h=(pos+lag<k).astype(float)-(k-lag)/k
        result+=dis@h
        den+=m*(k-lag)*lag/(k*k)
    return result/den

def truth_scale(x,y,k):
    """Description only. Cross-products of class contrasts across distinct groups."""
    n=len(y)
    if n%k or n<2*k:raise ValueError
    t=x.reshape(-1,k,x.shape[-1]);j=y.reshape(-1,k).argsort(1)
    z=np.take_along_axis(t,j[:,:,None],axis=1)
    z=z-z.mean(1,keepdims=True)
    b=(np.sum(z.sum(0)**2)-np.sum(z**2))/(len(z)*(len(z)-1)*k)
    return 2*b/(k-1)
