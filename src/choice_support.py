"""S294. How many distinct hidden choices are needed for orientation?

Each observation panel has T trials, K named items and one hidden target
per trial. For each replicate s the conditional mean is
  a_st + b_sj + g_s 1[y_t = j] h.
The two additive vector effects are unrestricted and g_s>0. Thus after
double centering a normalized mean is Z(y) h', Z_t = e_{y_t}-p with p
the empirical proportions. The p vector need never be supplied.
Traces of order 2 and 3 across different centered replicas give
  T^-1 sum_tj Z_tj^2 = 1-sum p^2,
  T^-1 sum_tj Z_tj^3 = 1-3 sum p^2+2 sum p^3 = 6 e_3(p).
These are the probabilities of 2 and 3 distinct labels in independent
draws from the empirical frequencies. Conditional independence between
the views suffices for unbiased product moments. Within one entire
view all positions and sensors may be correlated. Equality of the
conditional mean matrices, a population identifiability question,
does not require independence of views.

One label disappears into item effects. With two, swapping the two
labels and flipping h (and adjusting the item effects) is exactly
observationally equivalent. With at least three, the cubic identity
orients the line. Several Cartesian axes with their own offsets can be
stacked: their contributions add, so one diverse axis suffices, even if
other axes have no more than two labels. If every axis has at most two
the simultaneous swap preserves a Cartesian codebook.

Exact stability. Fix a noiseless Z(y) with sorted p1>=p2>=..., and
measure the distance to every opposite response Z(z) * (-b), b>=0.
If h is a unit vector it suffices to consider collinear alternatives
in the opposite closed half-space: orthogonal components only cost
extra squared error. At any fixed b>0 a least residual assignment
minimizes over a common offset v and per-row choices k:
  sum_t ||e_{y_t}+b e_k-v||^2.
Centering optimizes v exactly. Given v, k maximizes v_k-1[k=y_t].
Choose an index i maximizing v, assign every y_t != i to i, and assign
the rows y_t = i to i or to the best remaining column j. Break ties
consistently. Re-optimizing the offset cannot increase loss. Thus one
can take a constant alternative, or a map i -> j, all others -> i.
The constant has loss V=1-sum p^2 per trial. The map has loss
  V + 2 b^2 p_i(1-p_i) - 2 b p_i(1-p_i+p_j).
For b=1 choose the two highest masses. For free b use the best j != i
and b=(1-p_i+p_j)/(2(1-p_i)), reducing loss by
  p_i(1-p_i+p_j)^2/(2(1-p_i)).
For i != 1, p_j=p1 and p_i<=1/2, this gain increases in p_i since
the derivative has sign 1+p1-3p_i+2p_i^2 > 0. Exchanging i=1 and 2
changes the gain by (p1-p2)(1-p1-p2)^2/[2(1-p1)(1-p2)] >= 0.
So i=1, j=2 suffice. If the Frobenius norm of additive error after
centering is below half the separation distance, the true mean is
closer to the measurement than ANY opposite alternative by the
triangle inequality. This is a deterministic statement, not a
guarantee for any particular heuristic or empirical classifier.
"""
import numpy as np
from dataclasses import dataclass
from itertools import combinations

@dataclass(frozen=True)
class Support:
    distinct:int
    second:float
    third:float
    fixed_distance2:float
    free_distance2:float
    best_scale:float

def support(freq):
    f=np.asarray(freq,float)
    if f.ndim!=1 or len(f)<2 or np.any(f<0)or not np.isfinite(f).all()or f.sum()<=0:
        raise ValueError('frequency vector')
    p=np.sort(f/f.sum())[::-1]
    k=int(np.sum(p>0))
    if k==1:return Support(1,0.,0.,0.,0.,0.)
    # Stable computation via elementary symmetric sums, avoiding the
    # cancellation of two large moments in the low-diversity limit.
    a,b=p[:2];q=p[2:];r=q.sum()
    def symmetric(x):
        first=second=third=0.
        for v in x:
            third+=v*second;second+=v*first;first+=v
        return second,third
    v,c=symmetric(p)
    pair,_=symmetric(q)
    fixed=2*((a+b)*r+pair)
    scale=(2*b+r)/(2*(b+r))
    free=fixed-a*r*r/(2*(b+r))
    return Support(k,2*v,6*c,fixed,free,scale)

def centered(y):
    """Trial and item dimensions in the first two positions."""
    q=np.asarray(y,float)
    x=q-q.mean(0,keepdims=True)
    return x-x.mean(1,keepdims=True)
def template(labels,k):
    a=np.asarray(labels)
    if a.ndim!=1 or a.min()<0 or a.max()>=k or a.dtype.kind not in 'iu':raise ValueError('layout')
    return centered(np.eye(k)[a])
def products(x):
    """Input (trials,items,views) in any fixed scalar projection."""
    u=centered(x)
    if u.ndim!=3 or u.shape[-1]<3:raise ValueError('three views required')
    n=u.shape[0];r=u.shape[-1]
    a=u.sum(-1);b=(u*u).sum(-1);c=(u**3).sum(-1)
    return dict(raw2=((a/r)**2).sum()/n,raw3=((a/r)**3).sum()/n,
        cross2=(a*a-b).sum()/(n*r*(r-1)),cross3=(a**3-3*a*b+2*c).sum()/(n*r*(r-1)*(r-2)))
def collapse(p):
    i,j=np.argsort(-np.asarray(p),kind='stable')[:2]
    u=np.full(len(p),i);u[i]=j
    return u
def gain_counterexample():
    # Three choices, same positive amplitude across views within a
    # trial. A few rows with low gain make the sign witness fail.
    for n in range(3,20):
        labels=np.r_[np.zeros(n,dtype=int),1,2]
        a=np.r_[np.ones(n),.01,.01]
        z=centered(a[:,None]*np.eye(3)[labels])
        if (z**3).sum()<0:return n,z
    raise ArithmeticError('no example')
