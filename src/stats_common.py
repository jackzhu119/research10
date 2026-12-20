"""Participant-level summaries. Inputs are already paired differences per person."""
import numpy as np
from scipy.stats import ttest_1samp, binomtest

def holm(p):
    p = np.asarray(p, float)
    assert np.isfinite(p).all() and np.all((0<=p)&(p<=1))
    j=np.argsort(p)
    q=np.minimum(1,np.maximum.accumulate(p[j]*np.arange(len(p),0,-1)))
    return q[np.argsort(j)]

def describe(x, seed=12202026, draws=20000, *, null=0.):
    x=np.asarray(x,float)
    assert x.ndim==1 and np.isfinite(x).all() and len(x)>1
    n=len(x)
    samples=np.random.default_rng(seed).choice(x,(draws,n)).mean(axis=1)
    low,high=np.percentile(samples,[2.5,97.5])
    pos=int((x>null).sum());neg=int((x<null).sum())
    p=ttest_1samp(x,null).pvalue if np.ptp(x)>0 else (1.0 if x[0]==null else np.nan)
    loo=(x.sum()-x)/(n-1)
    return dict(n=n,estimate=x.mean(),lo=low,hi=high,median=np.median(x),sd=x.std(ddof=1),
                positive=pos,negative=neg,tied=n-pos-neg,p=p,
                sign_p=binomtest(pos,pos+neg).pvalue if pos+neg else 1,
                loo_min=loo.min(),loo_max=loo.max())
