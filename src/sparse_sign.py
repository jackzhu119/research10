"""S297. Orientation of arbitrary sparse positive departures, one panel.

Write Y_{ij}=a_i+b_j+S_{ij}, S>=0 with at most s nonzeros per row.
When K>2s each row difference in S has at most s strictly positive and
at most s strictly negative coordinates. Thus median_j (Y_ij-Y_lj)
equals a_i-a_l, *including when their supports differ*. Average these
differences over l to estimate row effects. After removing those row
effects and the column minima we get S minus its column minima. This
is a nonnegative sparse decomposition. No per-column salience,
exchangeability, shared gain, replication or prevalence is needed.
For either orientation a zero maximum trimmed row residual is both
necessary and sufficient, including on input arrays outside the model.

Consequently a positive panel has an exact negative explanation iff
each row has at most s strict deficits below the column maxima in S.
An exact positive decomposition need not identify the original S if
a column is always active. When s=1 this immediately recovers the
variable-gain sign condition of S296. At K=2s the median argument
need not hold: two rows with disjoint supports covering the items
and unequal indicator amplitudes can bias the ordinary median.

Let d be the entrywise max distance to all positive panels, and D
be half the largest (s+1)-th order statistic from the top in the
aligned nonnegative residual matrix. Then
    d <= D <= (3-2/T) d.
Indeed with the estimated row effects fixed, raise all estimated
column minima by D, then replace residuals >D after this shift with
their own nonnegative value and set the rest to zero. No row now has
more than s positive values and the error is <=D. Conversely, under a
perturbation delta in max norm, each pairwise median changes by at most
2 delta, with zero change for self pairs. The centered row effect moves
by at most 2 delta (T-1)/T. After column minimum subtraction, every cell
moves by at most (6-4/T) delta. This also bounds the movement of each
order statistic. Apply to a best approximant with statistic zero.

If the uncorrupted maximum (s+1)-th column deficit is L>0, the correct
orientation has smaller D under perturbations below L/(12-8/T).
This is a sufficient condition, not a calibrated uncertainty interval.
Complexity O(T^2 K) using selection, O(TK) scratch by processing rows.
"""
import numpy as np
from dataclasses import dataclass

@dataclass
class SparseFit:
    offset:np.ndarray
    columns:np.ndarray
    shift:np.ndarray
    distance:np.ndarray

    def fitted(self):
        return self.offset[...,None]+self.columns[...,None,:]+self.shift

def check(x,s):
    if x.ndim<2 or x.shape[-2]<2 or int(s)!=s or s<1 or x.shape[-1]<=2*s or not np.isfinite(x).all():raise ValueError('panel dimensions')
def align(x):
    # Avoid O(T^2 K) storage on large panels.
    t=x.shape[-2]
    return np.stack([np.median(x[...,i:i+1,:]-x,axis=-1).mean(-1)for i in range(t)],axis=-1)

def order_stat(z,s):
    k=z.shape[-1]-s-1
    return np.partition(z,k,axis=-1)[...,k].max(-1)
def fit(x,s=1):
    x=np.asarray(x,dtype=float);check(x,s)
    a=align(x)
    y=x-a[...,None]
    b=y.min(-2)
    h=y-b[...,None,:]
    g=order_stat(h,s)
    # Compare h directly to the unhalved statistic to preserve exact
    # ties when floating-point column offsets nearly cancel.
    sparse=np.where(h>g[...,None,None],h-.5*g[...,None,None],0.)
    return SparseFit(a,b+.5*g[...,None],sparse,g*.5)
def contrast(x,s=1):
    x=np.asarray(x,dtype=float);check(x,s)
    y=x-align(x)[...,None]
    neg=order_stat(y.max(-2,keepdims=True)-y,s)
    pos=order_stat(y-y.min(-2,keepdims=True),s)
    return (neg-pos)*.5
def margin(S,s=1):
    S=np.asarray(S,float);check(S,s)
    if np.any(S<0)or np.any((S>0).sum(-1)>s):raise ValueError('bad nonnegative shift')
    return order_stat(S.max(-2,keepdims=True)-S,s)
