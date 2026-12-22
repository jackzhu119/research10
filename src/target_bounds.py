"""S200. What can a target-stopped log identify?

Assume a latent detector stream with a well-defined hit time for each
class, possibly +infinity (no hit before administrative censoring). We
observe just the time of the REQUESTED class. We do not require the
underlying stream to ignore the request. Assume finite times are at
least a, and two finite opposite hit times on one path differ by at
least d>0. Outcomes on a path after the first logged target can be
extended by no further hits. The clock must be common. These restrictions
describe the timed-exclusion model and need justification in each setting.

First choice. Counting no selection as a failure, the proportion of actual
first choices that match the request lies between Pr(T<a+d) and Pr(T<inf).
To attain the upper bound give every path no opposite hit. To attain the
lower bound give every finite T>=a+d an opposite hit at a. At a+d equality
is feasible. Without a hard timing restriction the lower bound can be
zero. No assumption here about the law of requests or detector noise.

Different question. Among two request-specific distributions on *whole*
latent paths, minimize their total variation distance subject to the two
observed distributions of requested times. For equal finite empirical
samples X,Y of size n, let G_X(t),G_Y(t) count finite times <= t. Set
 D_X = max(0, max_t G_X(t)-G_Y(t-d)),  D_Y by reversal.
Then the sharp minimum TV is [D_X+D_Y-n]_+ / n.

Proof. Match observations on opposite requests whenever a common path is
possible: abs(x-y)>=d or either time missing. Each common path in the
overlap between the two laws induces a feasible match. Conversely, any
matching can be shared by both laws using the indicated pair of hit times,
and the unmatched amounts may be completed separately. Fractional matches
cannot improve the bound by the witness below. A match with x later than
y by at least d, including late +inf (or both +inf), can use at most
n-D_X pairs since a too-early prefix of X lacks sufficiently early Y.
This bound is achieved by taking the latest n-D_X of X against the
earliest n-D_X of Y in sorted order. The count inequality at each finite
late value ensures feasibility. Similarly for y later. Taking the first
orientation and up to n-D_Y of the remaining capacity in the second,
using the appropriate extremes separately, never reuses an item. Hence
the maximum cardinality is min(n,2*n-D_X-D_Y). This proves sharpness.

Dual witness. Let u,v maximize the two differences (smallest maximizers on
finite atoms). If D_X+D_Y>n, then |u-v|<d. The sets
    A=(v-d,u] and B=(u-d,v]
are incompatible on any one path. The excess of G_X(A)+G_Y(B) over n is
exactly the deficit in matches. This witness also bounds arbitrary laws:
if one can read the whole latent path then two disjoint recognition events
A and B give balanced discrimination at least (P_X(A)+P_Y(B))/2. This is
not an algorithm for reading the unobserved path from the observed time.
By symmetry of the witness constraints, its evaluation may use fresh data.

Largest gap with a common law: for k pairs with X earlier and n-k pairs
with Y earlier, the widest achievable minimum gap is obtained with the
same extremes construction (earliest k against latest k and vice versa).
Maximize over k by this exact bottleneck calculation. This inverts a
partial identification restriction, it does not search for a good detector.
Take missing late time minus a missing early time as +inf. Finite late
time minus a missing early time cannot be used. At d=0 allow both finite
marks in the same time bin. All bounds are sharp for the stated relaxation
only. A more constrained detector can make them conservative.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

def valid(x,y):
    x,y=np.asarray(x,float),np.asarray(y,float)
    if x.ndim!=1 or not len(x) or x.shape!=y.shape or np.isnan([x,y]).any() or min(x.min(),y.min())<0:raise ValueError
    return x,y

def check_d(d):
    if not (0<=d<np.inf):raise ValueError

def first(t,a,d):
    t=np.asarray(t,float);check_d(d)
    if not 0<=a<np.inf or not len(t) or np.isnan(t).any() or (t<a).any():raise ValueError
    return (t<a+d).mean(),np.isfinite(t).mean()

def directed(x,y,d):
    z=x[np.isfinite(x)]
    g=np.arange(1,len(z)+1)-np.searchsorted(y,z-d,side='right')
    i=np.argmax(np.r_[0,g])
    return (int(g[i-1]),z[i-1]) if i else (0,-np.inf)

def dual(x,y,d):
    x,y=valid(x,y);check_d(d);n=len(x)
    x=np.sort(x);y=np.sort(y)
    a,u=directed(x,y,d);b,v=directed(y,x,d)
    k=max(0,a+b-n)
    witness=(u,v) if k else None
    if k:
        assert abs(u-v)<d
        s,t=recognize(x,y,d,witness)
        if s.sum()+t.sum()!=n+k:raise ArithmeticError('Bad dual')
    return k,witness

def recognize(x,y,d,witness):
    # A neutral constant vote for X when the training set has no certificate.
    x,y=valid(x,y)
    if witness is None:return np.ones(len(x),bool),np.zeros(len(y),bool)
    u,v=witness
    if not abs(u-v)<d:raise ValueError('Not disjoint')
    return (x>v-d)&(x<=u),(y>u-d)&(y<=v)

def matching(x,y,d):
    x,y=valid(x,y);check_d(d);n=len(x)
    i,j=np.argsort(x),np.argsort(y)
    a,_=directed(x[i],y[j],d);b,_=directed(y[j],x[i],d)
    k=n-a;h=min(n-b,n-k)
    I=np.r_[i[n-k:],i[:h]];J=np.r_[j[:k],j[n-h:]]
    assert len(set(I))==len(I)==len(set(J))
    m=np.isfinite(x[I])&np.isfinite(y[J])
    assert np.all(abs(x[I[m]]-y[J[m]])>=d)
    return I,J

def graph(x,y,d):
    x,y=valid(x,y);check_d(d)
    finite=np.isfinite(x[:,None])&np.isfinite(y)
    dist=abs(np.subtract(x[:,None],y,out=np.zeros_like(finite,float),where=finite))
    g=csr_matrix((~finite)|(dist>=d))
    return int(np.sum(maximum_bipartite_matching(g)==-1))

def widest(x,y):
    x,y=valid(x,y);x=np.sort(x);y=np.sort(y);n=len(x)
    def width(a,b,k):
        if not k:return np.inf
        late=b[n-k:];early=a[:k]
        f=np.isfinite(late)
        if not f.any():return np.inf
        return (late[f]-early[f]).min()
    return max(min(width(x,y,k),width(y,x,n-k)) for k in range(n+1))
