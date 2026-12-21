"""Two-sided t and equal-probability sign tests with log-scale tail arithmetic."""
import numpy as np
from scipy.special import betaln,hyp2f1,logsumexp,gammaln
from scipy.stats import t as student

def log_student(t,df):
    if df<1 or not np.isfinite(t):raise ValueError('Finite t and positive degrees of freedom required')
    if abs(t)<10:return np.log(2)+student.logsf(abs(t),df)
    a,b,x=df/2,.5,df/(df+t*t)
    return a*np.log(x)-np.log(a)-betaln(a,b)+np.log(hyp2f1(a,1-b,a+1,x))

def log_sign(pos,neg):
    if min(pos,neg)<0:raise ValueError('Nonnegative counts required')
    n=pos+neg
    if abs(pos-neg)<=1:return 0.
    k=np.arange(min(pos,neg)+1)
    return np.log(2)*(1-n)+gammaln(n+1)+logsumexp(-gammaln(k+1)-gammaln(n-k+1))

def holm_log10(logp):
    p=np.array(logp,dtype=float)
    if not np.isfinite(p).all() or (p>0).any():raise ValueError('Expected finite log10 p values')
    order=np.argsort(p)
    return np.minimum(0,np.maximum.accumulate(p[order]+np.log10(np.arange(len(p),0,-1))))[np.argsort(order)]
