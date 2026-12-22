"""S204. All binary costs and minimal full-path information from timed logs.

This specializes coarse_graph to two logged request times; the compatibility
condition is |x-y|>=d or either mark is a timeout. Clock ticks need not
start at zero. Let F,G be the two sub-CDFs on finite times (a timeout is
never included). H(z) is the smallest possible optimal difference of true
positives minus z times false positives, simultaneously at every price z.

H(z) = max(0,1-z, U(z)+V(z)-z), z>=0, where
 U(z) = max(0, max_u F(u)-z G(u-d)),
 V(z) = max(0, max_v z G(v)-F(v-d)).

Indeed, to beat both trivial tests there must be a nonempty set A of
positive observations and a nonempty set B of negative observations
incompatible with all of A. Neither can contain a timeout. For the largest
observations u,v in A,B, enlarge to the two intervals (v-d,u] and (u-d,v].
All their cross-pairs still have gap strictly less than d. The objective
is F(u)-F(v-d) + z[G(v)-G(u-d)] - z. The separate maxima cannot overstate
a nontrivial optimum: when v>=u+d the sum minus z is <=0, when u>=v+d
it is <=1-z, and when one maximum is the empty set it is also trivial.
A maximizing u or v may be taken on its own finite observed atoms.

With sorted times the slopes of each family of lines are ordered. Compute
the two upper envelopes by stacks and merge breakpoints by one sweep.
Include the two trivial lines and take a final envelope. The intercept
and negative slope drops between consecutive lines (beginning with 1-z
and ending with 0) give the two masses of each least-informative leaf.
This follows from H(z)=sum_j (p_j-z q_j)_+ and uniqueness of the derivative
jumps, merging leaves at equal ratios. The likelihood ratio is the price
at which the line changes. The minimum gap assumption d is an input,
not chosen by the algorithm. Complexity O(n log n) for unsorted n raw
observations, O(n) arithmetic after sorting with two-pointer CDF scans.
The number of distinct risk intervals is O(n). Integer counts and rational
breakpoints avoid tolerance-dependent removal of tiny atoms. Logarithms
or held probabilities are the only floating evaluations of the frontier.

A dual certificate is defined for EVERY possible test time, not just
observed atoms. On nontrivial segments u is nonincreasing, v nondecreasing.
The row witness A shrinks and the column witness B grows as z increases.
For a row time x, define f(x) as z/(1+z) at the first exit from A. For
column y, define g(y) at first entry into B. The trivial all and none
segments extend these events, a timeout never belongs to either finite
interval. Incompatibility implies f(x)<=g(y) whenever x~y. The resulting
log-score bound of coarse_graph equals the optimum on the observed masses.
This definition needs neither an unobserved time nor a fitted target label
when scoring the corresponding marker. It can be evaluated out of sample.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import groupby
from bisect import bisect_right,bisect_left
import numpy as np
from coarse_graph import information

@dataclass(frozen=True)
class Line:
    a:int
    b:int
    u:int|None=None
    v:int|None=None

def hull(lines):
    """List of (start, a-b*z), z>=0, right derivative at ties."""
    stack=[];previous=None
    for w in lines:
        if previous is not None and w.b>previous:raise ValueError('Unordered slopes')
        previous=w.b
        if stack and w.b==stack[-1][1].b:
            if w.a<=stack[-1][1].a:continue
            stack.pop()
        while stack:
            start,prev=stack[-1]
            price=F(prev.a-w.a,prev.b-w.b)
            if price>start:break
            stack.pop()
        stack.append((price if stack else F(0),w))
    return stack

def sample(x):
    t=np.asarray(x)
    if t.ndim!=1 or not len(t) or t.dtype.kind not in 'iuf':raise ValueError('Invalid observations')
    if (t<0).any() or np.isnan(t).any():raise ValueError
    v=t[np.isfinite(t)]
    if not np.equal(v,np.floor(v)).all():raise ValueError('Use integral clock ticks')
    return sorted(map(int,v)),len(t)

def scan(x,y,d):
    # Finite distinct atoms, counts at the atom and for the opposite prefix.
    i=0;j=0
    for u,members in groupby(x):
        i+=sum(1 for _ in members)
        while j<len(y) and y[j]<=u-d:j+=1
        yield u,i,j

def sums(L,R,d,T):
    i=j=0
    while True:
        u=L[i][1];v=R[j][1]
        if u.u is not None and v.v is not None and abs(u.u-v.v)<d:
            w=Line(u.a+v.a,T+u.b+v.b,u.u,v.v)
            assert 0<=w.a<=T and 0<=w.b<=T
            yield w
        if i+1>=len(L) and j+1>=len(R):break
        a=L[i+1][0] if i+1<len(L) else None
        b=R[j+1][0] if j+1<len(R) else None
        if b is None or (a is not None and a<=b):i+=1
        if a is None or (b is not None and b<=a):j+=1

@dataclass
class Frontier:
    mass:int
    segments:list
    d:int
    def blocks(self):
        lines=[Line(self.mass,self.mass)]+[s for _,s in self.segments]+[Line(0,0)]
        blocks=[(x.a-y.a,x.b-y.b) for x,y in zip(lines,lines[1:]) if (x.a,x.b)!=(y.a,y.b)]
        assert all(min(a,b)>=0 for a,b in blocks)
        assert sum(x for x,y in blocks)==sum(y for x,y in blocks)==self.mass
        return blocks
    def value(self,num=1,den=1):
        return max(den*w.a-num*w.b for _,w in self.segments)
    def info(self):return information(self.blocks())
    def scores(self,x,y):
        """Row floors and column ceilings for independent or training samples."""
        sample(x);sample(y)
        x,y=np.asarray(x),np.asarray(y)
        z=[(p,w) for p,w in self.segments if w.u is not None]
        if not z:return np.full(x.shape,.5),np.full(y.shape,.5)
        u=[-w.u for p,w in z]
        v=[w.v for p,w in z]
        assert u==sorted(u) and v==sorted(v)
        tail=self.segments[-1]
        b=np.array([float(p/(1+p)) for p,w in z]+[float(tail[0]/(1+tail[0])) if tail[1].u is None else 1.])
        def pos(a,first):
            if np.isinf(a):return 0 if first else len(u)
            a=int(a)
            if first:return min(bisect_right(u,-a),bisect_left(v,a+self.d))
            return max(bisect_right(u,-a-self.d),bisect_left(v,a))
        return b[[pos(t,True) for t in x]],b[[pos(t,False) for t in y]]

def frontier(x,y,d):
    if not isinstance(d,(int,np.integer)) or d<0:raise ValueError('Use a nonnegative integer separation')
    d=int(d)
    x,n=sample(x);y,m=sample(y)
    T=n*m
    a=[Line(0,0)]+[Line(i*m,j*n,u=u) for u,i,j in scan(x,y,d)]
    b=[Line(0,0)]+[Line(-j*m,-i*n,v=v) for v,i,j in scan(y,x,d)]
    U=hull(reversed(a));V=hull(b)
    lines=[Line(T,T),*sums(U,V,d,T),Line(0,0)]
    return Frontier(T,hull(lines),d)

def log_certificate(f,g):
    if not (np.all(f>0) and np.all(g<1)):return -np.inf
    return .5*(np.log2(2*f).mean()+np.log2(2*(1-g)).mean())
