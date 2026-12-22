"""S197. Evidence for current allocation, invariant to calibration within strata.

The evaluation design has a finite number of fixed positions per stratum.
Condition on the (possibly unknown) class counts K in each stratum. Under the
null, after all previous labels, previous observations, and the current score
are known, the next label is drawn from the remaining proportions p_i(K) in
its stratum. Dependence on previous labels and nonstationary scores are
allowed. Fixed order templates within a count table do not meet this null.

Choose payoffs u_i in [0,1]^C *before revealing the label*. A choice used
here is the sequential midrank, separately for each score component and
stratum. Every strictly increasing rescaling at the stratum/component level
preserves the ranks including ties. This is an invariant of the measurements,
not an assumption of exchangeable or continuous EEG. The rank sequences,
with ties, reconstruct the within-cell weak order by inserting each new
observation into the ordered prefix. No absolute amplitudes are needed.

For 0<=theta<=1 the multiplier 1+theta*a_i(K), with
  a_i(K) = u_i[Y_i] - p_i(K).u_i,
has mean one under the conditional null and is nonnegative. Integrate the
product over one uniform theta for the WHOLE prefix, yielding M_t(K).
As in S195, the minimum over presently feasible K is valid at any stopping
time: it is dominated on every path by M_t(K_true), a nonnegative mixture
martingale conditionally on the initial count table. This does not assert
that the minimum is itself a martingale. Fixed finite horizons suffice.

Vertex reduction. For a *fixed recorded prefix*, the gains a_i(K) are affine
in K if scores/payoffs do not depend on hypothesized values of K. On the
convex feasible set, 1/M_t(K) is convex. Thus the minimum M_t is attained
at a vertex. With fixed integer margins and lower bounds from observed
counts the transportation polytope has integral vertices. In the balanced
two-parity setup the only candidates are the two surviving endpoint counts.

Proof of the radial step (a Ball-type integral inequality). Write
 f_K(s) = product_i (1+s*a_i(K)), 0<=s<=1. It is strictly positive on the
open interval. Take K=sum_j w_j K_j with two positive convex weights. Put
M_j=integral f_{K_j}. Let s_j(v) be the quantile of the density f_{K_j}/M_j
for 0<v<1. Define 1/s=sum w_j/s_j and b_j=w_j*s/s_j, so sum b_j=1. At this
point each factor of f_K(s) is the b-weighted arithmetic mean of its two
counterparts at s_j. Consequently f_K(s)>=product f_{K_j}(s_j)^b_j.
Differentiation gives
  ds/dv = sum b_j^2 M_j/(w_j f_{K_j}(s_j)).
The weighted arithmetic-geometric inequality gives
  f_K(s) ds/dv >= product (b_j M_j/w_j)^b_j >= 1/(sum w_j/M_j).
The last inequality applies the same mean inequality to the reciprocals.
Integrate over v. This direct proof does not require a maximum at the origin.
A discrete prior on strengths need not have the same vertex property.

Products are polynomials of degree at most t in theta. Gauss-Legendre with
floor(t/2)+1 nodes integrates them exactly in real arithmetic. In numerical
evaluation take logs and use logsumexp. Prefix computation requires no future
counts, no score threshold, no fitted alternative and no choice of a slope.
"""
from functools import lru_cache
import numpy as np
from scipy.special import logsumexp,roots_legendre
from design_evidence import local

def midrank(x,groups):
    x=np.asarray(x,float);groups=np.asarray(groups)
    if (x.ndim not in (1,2) or not len(x) or groups.shape!=(len(x),)
        or not np.isfinite(x).all()):raise ValueError('Bad data')
    out=np.empty_like(x)
    history={}
    for j,(value,g) in enumerate(zip(x,groups)):
        earlier=history.setdefault(g,[])
        if earlier:
            z=x[earlier]
            out[j]=(.5+(z<value).sum(axis=0)+.5*(z==value).sum(axis=0))/(1+len(z))
        else:out[j]=.5
        earlier.append(j)
    return out

@lru_cache(maxsize=64)
def legendre(t):
    r,w=roots_legendre(t//2+1)
    return (r+1)*.5,np.log(w*.5)

def log_average(gain):
    a=np.asarray(gain,float);n=a.shape[-1]
    if not n or not np.isfinite(a).all() or np.max(abs(a))>1+1.e-12:raise ValueError('Invalid gains')
    theta,logw=legendre(n)
    u=np.log1p(a[...,None]*theta).sum(axis=-2)
    q=logsumexp(u+logw,axis=-1)
    return np.where((a==0).all(-1),0,q)

def prefix_integral(gain):
    a=np.asarray(gain,float)
    if not np.isfinite(a).all() or np.max(abs(a))>1+1.e-12:raise ValueError
    s,w=legendre(a.shape[-1])
    v=logsumexp(np.log1p(a[...,None]*s).cumsum(axis=-2)+w,axis=-1)
    return np.where((a!=0).cumsum(axis=-1)==0,0,v)

def two_cells(y,score,m,*,full=False):
    """Use y for the audit, never to construct the class ranks."""
    rank=midrank(score,np.arange(len(score))%2)
    h,d,a,r,lo,hi=local(y,2*rank-1,m)
    past=np.arange(len(y))[None,:]<=np.arange(len(y))[:,None]
    def partial(k):
        u=np.where(past,h-(k[:,None]-a)/r,0)*d
        return log_average(u)
    low=partial(lo);high=partial(hi)
    best=np.minimum(low,high)
    out=dict(minimum=best,low=low,high=high,rank=rank,lo=lo,hi=hi)
    if full:
        path=prefix_integral((h-(lo[-1]-a)/r)*d)
        if len(h)!=2*m or lo[-1]!=hi[-1]:raise ValueError('Need the complete path for the oracle')
        np.testing.assert_allclose(path[-1],best[-1],atol=1.e-10)
        out['fixed']=path
    return out

def score_path(y,score,prior):
    """Compare evidence under two known laws with the count-robust strategy."""
    from design_evidence import sweep
    m=len(y)//2
    u=two_cells(y,score,m,full=True)
    t=np.arange(len(y))
    z=2*u['rank']-1
    p=sweep(y,np.zeros(len(y)),m,prior)['aligned']
    v=np.where(t%2==0,p,1-p)
    u['nominal']=prefix_integral(z*(y-v))
    w=(m-np.cumsum(y)+y)/(2*m-t)
    u['quota']=prefix_integral(z*(y-w))
    return u
