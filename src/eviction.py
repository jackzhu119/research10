"""S131. What a full stepwise replacement of the sign-specific memory reveals.

Let s be the within-state population SD, m the mean, h the fixed gain and
C_i the sum of the first i features. Within a linear segment the observed
floor d_i from known origin c implies
    C_i/i - (d_i+1-c)s/(hi) <= m <= C_i/i - (d_i-c)s/(hi).
Using closed outer intervals retains ties. If a segment starts at an
unknown point in [c0,c1], use c0 on the left and c1 on the right.
All pairs of lower and upper functions have to intersect in this sense,
which eliminates m and bounds s. Rectangular enclosures can accept
extra candidates. This is not a probability model.

For a constant completed packet length n < L = q*n+r, suppose both signs
were full. Define the moment feature f(u)=(u,u^2). The increment to the
balanced raw moments equals the new sum of f minus the evicted sum, all
divided by 2L. When r>0, the q-th previous packet of this sign loses its
first n-r observations and the (q+1)-st loses its final r. For r=0 just
the q-th packet is lost. This follows by slicing the old sign-specific
tail into r oldest and then q full packets. Candidate timestamp masks
are distinct. Conditional on full-dimensional continuous drives, equality
of their first sums lies in a finite union of proper hyperplanes. Unique
continuous observations require enough independent motion within each
packet to identify mean and scale. Display rounding need not preserve
uniqueness. Swapping all sign names always remains invisible.
"""
from dataclasses import dataclass
import numpy as np
from functools import lru_cache

@dataclass(frozen=True)
class Box:
    lo:float
    hi:float
    low_sd:float
    high_sd:float
    rows:int=0
    def contains(self,mu,sd):
        return self.lo<=mu<=self.hi and self.low_sd<=sd<=self.high_sd

UNKNOWN=Box(-np.inf,np.inf,0.,np.inf)

def inequalities(x,display,step=54.6):
    x=np.asarray(x,float);display=np.asarray(display)
    if x.ndim!=1 or x.shape!=display.shape or step<=0 or not np.isfinite(x).all():raise ValueError('Invalid input')
    if not np.issubdtype(display.dtype,np.integer) or not np.all((display>=204)&(display<=3890)):
        raise ValueError('Expected native integer display')
    i=np.arange(len(x));sat=(display==204)|(display==3890)
    # At an ambiguous clipping observation restart the integral with its outer interval.
    reset=np.maximum.accumulate(np.where(sat,i+1,0))
    use=~sat;begin=reset[use]
    k=i[use]+1-begin
    origin=np.r_[2047.5,display][begin]
    end=origin+(begin>0)
    sums=np.r_[0.,np.cumsum(x)]
    c=sums[i[use]+1]-sums[begin]
    lower=2*(display[use]+1-origin)
    upper=2*(display[use]-end)
    return k,c,lower,upper

def enclose(x,display,step=54.6):
    k,c,a,b=inequalities(x,display,step)
    return project(k,c,a,b,step)

def project(k,c,a,b,step):
    if not len(k):return UNKNOWN
    # Coefficients a,b are doubled integer displacements. Their cross
    # product differences retain integer zeros without a division.
    det=a[:,None]*k[None,:]-b[None,:]*k[:,None]
    diff=(2*step)*(c[:,None]*k[None,:]-c[None,:]*k[:,None])
    pos=det>0;neg=det<0
    if ((det==0)&(diff>0)).any():raise ValueError('Inconsistent motion constraints')
    l=max(0.,np.nextafter(np.max(diff[pos]/det[pos],initial=0.),-np.inf))
    u=np.nextafter(np.min(diff[neg]/det[neg],initial=np.inf),np.inf)
    if u<l or u<=0:raise ValueError('No positive scale')
    if np.isinf(u):return Box(-np.inf,np.inf,l,u,len(k))
    lo=np.max((c-np.maximum(a*l,a*u)/(2*step))/k)
    hi=np.min((c-np.minimum(b*l,b*u)/(2*step))/k)
    if hi<lo:raise ValueError('Inconsistent mean constraints')
    return Box(np.nextafter(lo,-np.inf),np.nextafter(hi,np.inf),l,u,len(k))

def compatible(before,after,shifts):
    """Necessary, inclusive, two-moment test. No similarity cutoff."""
    a,b=np.asarray(shifts).T
    lower=np.maximum(before.lo,after.lo-a)
    upper=np.minimum(before.hi,after.hi-a)
    one=lower<=upper
    if not np.isfinite([before.high_sd,after.high_sd,lower.min(),upper.max()]).all():
        return one,one.copy()
    change_min=after.low_sd**2-before.high_sd**2
    change_max=after.high_sd**2-before.low_sd**2
    d1=b-a*(2*lower+a);d2=b-a*(2*upper+a)
    return one,one & (np.maximum(d1,d2)>=change_min) & (np.minimum(d1,d2)<=change_max)

def powers(x):
    return np.stack((x,x*x),axis=-1)

@lru_cache(maxsize=256)
def eligible(t,n,L):
    q,r=divmod(L,n)
    if q<1 or t<q+int(r>0):raise ValueError('No mature match')
    if r:
        a,b=np.tril_indices(t-q+1,-1)
    else:
        a=np.arange(t-q+1);b=np.full_like(a,-1)
    return np.column_stack([a,b])

def shifts(x,t,L):
    """Only packet inputs and time are supplied. Neither axis labels nor path outcomes."""
    n=x.shape[1];r=L%n
    edges=eligible(t,n,L)
    h=powers(x[:t+1])
    total=h[t].sum(0);out=h[:t,:n-r].sum(1)[edges[:,0]]
    if r:out=out+h[:t,n-r:].sum(1)[edges[:,1]]
    return edges,(total-out)/(2*L)

def correct(signs,t,n,L):
    q,r=divmod(L,n);indices=np.flatnonzero(signs[:t]==signs[t])
    if len(indices)<q+int(r>0):raise ValueError('Reference occupancy below required support')
    return indices[-q],indices[-q-1] if r else -1

def relations(N,links):
    """Parity closure. Every packet between successive same-side packets is opposite."""
    graph=[[] for _ in range(N)]
    def add(i,j,flip):
        graph[i].append((j,flip));graph[j].append((i,flip))
    for t,a,b in links:
        add(t,a,0)
        if b>=0:
            add(t,b,0)
            for h in range(b+1,a):add(t,h,1)
    labels=np.full(N,-1,int);state=np.zeros(N,int)
    for j in range(N):
        if labels[j]>=0:continue
        labels[j]=j
        queue=[j]
        while queue:
            u=queue.pop()
            for child,flip in graph[u]:
                want=state[u]^flip
                if labels[child]>=0:
                    if state[child]!=want:raise ValueError('Contradictory parity path')
                else:labels[child]=j;state[child]=want;queue.append(child)
    return labels,state
