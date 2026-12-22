"""S176. Exact linear cancellation for two opposite phase-dependent inputs.

At fixed packet lengths p and q, for any common integrable contrast h on
[0,1), add p*integral_I h to each p-grid sample and subtract q*integral_J h
from each q-grid sample. The change of a linear location is integral h*(a-b),
where a=p*w_i and b=q*w_j on each cell and w is the sample weight. This
vanishes for all h iff a=b almost everywhere (take h=a-b). Since each grid
has its own step representation, jumps can occur only at shared boundaries.
The common interior breakpoints are k/g, g=gcd(p,q), 1<=k<g. Any function
constant on these g intervals works. Independent contrasts allow the argument
pair by pair. An unmatched packet necessarily has zero weights until paired.

Use a simultaneous age clock: each pair consumes (p+q)/2 units on each side.
T=min(2L,sum(p+q)). For each member of a pair with b=p+q and R of its
combined ticks retained, the ideal density is b/(2T) over its final R/b
fraction of phase. Orthogonal projection in the sum of the two phase L2
norms onto the space above takes the mean in each common cell (the ideal is
the same on both sides). Equivalently let k,r=divmod(R*g,b). Retain the
last k cells, fraction r/b of the preceding cell and no others. This unique
least-squares solution already has nonnegative weights and aggregate mass
R/T. The squared approximation error summed over both members equals
r*(b-r)/(2*g*T*T); at most one pair is partially retained. At common
lengths a closed clock reproduces the literal complete, unmasked queues.
For coprime lengths a partial suffix can only be given uniform density.

This constrains one linear location under a specified representation.
Neither a nonlinear gain nor endogenous stopping is covered by this theorem.
"""
from collections import deque
from math import gcd
import numpy as np
from marginal_reference import raw,normalize,valid

def factors(p,q,R):
    b=p+q;g=gcd(p,q)
    if min(p,q)<1 or not 0<=R<=b:raise ValueError('Invalid combined retention')
    k,r=divmod(g*R,b)
    return b,g,k,r

def weights(p,q,R,T):
    if T<=0 or R>T:raise ValueError('Bad exposure')
    b,g,k,r=factors(p,q,R)
    a=np.zeros(g)
    if k:a[g-k:]=1
    if r:a[g-k-1]=r/b
    return tuple(np.repeat(a,n//g)*b/(2*n*T) for n in (p,q))

def distortion(p,q,R,T):
    b,g,k,r=factors(p,q,R)
    return r*(b-r)/(2*g*T*T)

class Record:
    """Cumulative first- and second-moment integrals in common cells."""
    def __init__(self,a,b):
        self.size=len(a)+len(b)
        self.g=gcd(len(a),len(b))
        def moments(x):
            z=x.reshape(self.g,-1,x.shape[1])
            return np.stack([z.mean(1),(z*z).mean(1)],axis=-1)
        values=(moments(a)+moments(b))[::-1]/2
        self.integrals=np.concatenate([np.zeros_like(values[:1]),values.cumsum(0)])
        self.total=self.integrals[-1]*(self.size/self.g)
    def retain(self,R):
        if not 0<=R<=self.size:raise ValueError('Outside pair')
        k,r=divmod(R*self.g,self.size)
        z=self.integrals[k]*self.size
        if r:z=z+r*(self.integrals[k+1]-self.integrals[k])
        return z/self.g

class PhaseBalanced:
    """Read before each packet. One unmatched packet is held until its partner.

    Only the boundary pair can be partially used. A completed pair is added
    and removed once. Memory is O(L + maximum packet length) for one axis,
    with amortized constant work per incoming sample.
    """
    def __init__(self,L,initial):
        if int(L)!=L or L<2:raise ValueError('Invalid memory capacity')
        self.limit=2*int(L)
        self.initial=np.asarray(initial,float).copy()
        self.start=raw(self.initial)
        self.total=np.zeros_like(self.start)
        self.entries=deque();self.n=0;self.pending=None
    def moments(self):
        if not self.n:return self.start.copy()
        if self.n<=self.limit:return self.total/self.n
        z=self.entries[0]
        return (self.total-z.total+z.retain(self.limit-self.n+z.size))/self.limit
    def affine(self):
        loc,invalid=normalize(self.moments(),self.initial)
        if invalid.any():
            # Preserve the projected location; only scale defaults on a zero variance.
            loc[invalid,0]=self.moments()[invalid,0]
        return loc
    def consume(self,x):
        x=valid(x,len(self.start))
        if self.pending is None:self.pending=x.copy();return
        z=Record(self.pending,x)
        self.pending=None
        self.entries.append(z);self.total+=z.total;self.n+=z.size
        while self.n-self.entries[0].size>=self.limit:
            a=self.entries.popleft();self.n-=a.size;self.total-=a.total
