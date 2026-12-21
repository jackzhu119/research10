"""S126. Paired packets and the age band carrying the signed assignment.

Fix the samples. Each complete pair contains either (+,-) or (-,+). Within
a pair both lengths are identical. Lengths need not agree between pairs.
An optional last packet has n samples. Call its sign A. A simultaneous flip
of all names leaves the state unchanged. H is the common length before n.

A timestamp's raw moment feature is f(x)=(x,x²). At age a, counted from 0
at the newest sample of its own sign, the coefficient before averaging signs
is k_H(a)=1/min(H,L) if a<min(H,L) and (a>0 or H>=L), otherwise 0.
In a completed pair, both members cover identical old ages. A subsequent
unmatched packet moves only the A observations by n age slots. For old age a,
their two coefficients become u=k_{H+n}(a+n)/2 and v=k_H(a)/2. Swapping
a pair only interchanges its u and v. Different pairs occupy disjoint
timestamp sets. Hence a pair matters exactly when any of its u and v differ.
If r pairs matter, the raw moment coefficient matrix takes precisely 2^r
different values. Each occurs 2^(number of pairs - r) times. For continuous
full-dimensional drives this separates means with probability one. Under
independent fair orientations and fixed drives these coefficients have r
bits of entropy. There is no claim for selected durations, digitized output,
a learned human decoder or feedback-altered drives.

For n=0 all u=v. If H>=L, u-v is -1/(2L) on the old age band
[max(0,L-n),L) and zero elsewhere. At a common length n>0 this crosses
one pair if L<=n or n divides L, two otherwise. Before maturity the two
denominators can differ in the interior. Connection to the expected state:
replace each pair of features by their raw-feature average on that shared
age axis, apply both kernels to the same sequence, and add the actual new
feature contributions. No sample should be squared after averaging.
"""
import numpy as np
from marginal_reference import valid,raw,normalize

def kernel(a,H,L):
    return int(0<=a<min(L,H) and (a>0 or H>=L))

def affected(lengths,n,L):
    """Affected indices in chronological order, exact integers."""
    H=sum(lengths);a=0;hit=[]
    for j,m in reversed(list(enumerate(lengths))):
        if H>=L:
            changed=a<L and a+m>max(0,L-n) and n>0
        else:
            changed=any(kernel(q+n,H+n,L)*min(H,L)!=kernel(q,H,L)*min(H+n,L) for q in range(a,a+m))
        if changed:hit.append(j)
        a+=m
        if a>=L:break
    return hit[::-1]

def rotation(lengths,n,L,orientation):
    """Rational numerators in chronological stimulus order with a common denominator."""
    if not lengths:raise ValueError('Need past pairs')
    H=sum(lengths);A=min(L,H+n);B=min(L,H)
    u=[];v=[];a=H
    for m,sign in zip(lengths,orientation,strict=True):
        ages=range(a-1,a-m-1,-1)
        p=[B*kernel(k+n,H+n,L) for k in ages]
        q=[A*kernel(k,H,L) for k in ages]
        u.extend(p+q if sign==0 else q+p)
        a-=m
    v.extend(B*kernel(j,H+n,L) for j in range(n-1,-1,-1))
    return tuple(u+v),2*A*B

class PairClock:
    """A sign-free O(Ld)-storage observer with O(nd) cost per packet.

    Carries a circular buffer of pair-averaged powers and their sum. For a
    lone packet, subtract exactly the shared history it will displace.
    The caller supplies the pairing clock. Completed pairs must have equal
    lengths, including lengths in excess of L.
    """
    def __init__(self,L,initial):
        if int(L)!=L or L<2:raise ValueError('Bad capacity')
        self.L=int(L)
        self.initial=np.array(initial,dtype=float)
        self.current=raw(self.initial);self.d=len(self.initial)
        self.buffer=np.zeros((self.L,self.d,2))
        self.total=np.zeros_like(self.current)
        self.tail=0;self.size=0;self.waiting=None
    def moments(self):return self.current.copy()
    def affine(self):return normalize(self.current,self.initial)[0]
    def _moment(self):
        if self.size==0:return self.current.copy()
        w=self.total if self.size==self.L else self.total-self.buffer[(self.tail-1)%self.L]
        return w/self.size
    def consume(self,packet):
        a=valid(packet,self.d)
        z=a[-self.L:]
        x=np.stack((z,z*z),axis=2)
        n=len(x);m=min(self.size+n,self.L)
        pos=(self.tail+np.arange(n))%self.L
        remove=self.buffer[pos].sum(0)
        if self.waiting is None:
            self.waiting=(len(a),x)
            pending=x[-1] if m<self.L else 0.
            u=(self.total-remove+x.sum(0)-pending)/m
            self.current=.5*(u+self._moment()) if self.size else u
        else:
            size,past=self.waiting
            if len(a)!=size:raise ValueError('Unequal pair lengths')
            value=.5*(x+past)
            self.buffer[pos]=value
            self.total=self.total-remove+value.sum(0)
            self.size=m;self.tail=(self.tail+n)%self.L
            self.waiting=None
            self.current=self._moment().copy()
