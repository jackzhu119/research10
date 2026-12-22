"""S257. Exact retrieval of time-stamped sequences from a quantized trace.
An affine fit a + b*x_i has per-sample error <= 1/2 iff all pairwise
slope intervals [(t_j-t_i-1)/(x_j-x_i),(t_j-t_i+1)/(x_j-x_i)] intersect
at a positive b. Necessity follows by subtraction. For sufficiency, all
unit intervals centered at (t_i-b*x_i) intersect pairwise, hence have a
common intercept. No independence or stochastic noise model is needed.
"""
from bisect import bisect_left,bisect_right
from fractions import Fraction
from decimal import Decimal
import numpy as np

def ticks(s,k=9):
    q=Decimal(str(s))*(10**k)
    if q!=int(q):raise ValueError('Use finer ticks')
    return int(q)
def interval(x,t):
    """Use unbounded integers throughout slope comparisons, not int64 products."""
    if len(t)!=len(x) or len(t)<2:raise ValueError('length')
    x=tuple(map(int,x));t=tuple(map(int,t))
    if any(a>=b for a,b in zip(x,x[1:])):raise ValueError('hardware not increasing')
    lo,up=(0,1),None
    for j in range(1,len(x)):
        for i in range(j):
            u=x[j]-x[i];v=t[j]-t[i]
            if v<0:return None
            if (v-1)*lo[1]>lo[0]*u:lo=(v-1,u)
            if up is None or (v+1)*up[1]<up[0]*u:up=(v+1,u)
            if lo[0]*up[1]>up[0]*lo[1]:return None
    return Fraction(*lo),Fraction(*up)
class ClockIndex:
    """Sorted invariant from the first two independent intervals.
    This is a necessary compatibility test only: verify every survivor
    against all pairs. No tolerance parameter or floating-point sorting.
    """
    def __init__(self,words):
        if not len(words):raise ValueError
        self.words=[tuple(map(int,w))for w in words]
        self.length=len(self.words[0])
        if self.length<3 or not all(len(w)==self.length and all(a<b for a,b in zip(w,w[1:]))for w in self.words):
            raise ValueError('Use ordered windows of equal length >=3')
        s=sorted((Fraction(w[2]-w[0],w[1]-w[0]),k) for k,w in enumerate(self.words))
        self.inv,self.ix=zip(*s)
    def query(self,t):
        t=tuple(map(int,t))
        if len(t)!=self.length:raise ValueError
        c=t[1]-t[0];d=t[2]-t[0]
        if c<0 or d<c:return [],0
        l=bisect_left(self.inv,Fraction(d-1,c+1))
        h=bisect_right(self.inv,Fraction(d+1,c-1)) if c>1 else len(self.inv)
        candidates=self.ix[l:h]
        return [i for i in candidates if interval(self.words[i],t) is not None],len(candidates)
def votes(n_events,windows):
    """Unique votes on the first observed anchor of each pair, mapped to
    a unique row in the reference table. No merging across ambiguous votes."""
    v=[set()for _ in range(n_events)]
    for query,keys in windows:
        if len(keys)!=1:continue
        for row,key in zip(query,keys[0],strict=True):v[row].add(key)
    linked=np.array([next(iter(t))if len(t)==1 else -1 for t in v],int)
    mult=np.bincount(linked[linked>=0])
    invalid=[i for i,k in enumerate(linked) if k>=0 and mult[k]>1]
    linked[invalid]=-1
    return linked,np.array([len(t)for t in v]),len(invalid)
