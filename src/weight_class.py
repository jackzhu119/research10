"""S133. Equivalence under two terminal reads for arbitrary real inputs.

Each observation is a linear functional of the timestamp sequence of raw
powers (x, x^2). A coefficient is zero or 1/(K*d), K the number of nonempty
queues and d the occupied length of the relevant queue. A newly started
queue of length 1 has no positive coefficients. This is the only occupied
length that can be absent from the nonzero histogram. Different weight
vectors disagree on the linear moment outside a finite union of hyperplanes
in the drive space. No genericity assumption is used when counting weights.
Class membership is sufficient for equality of real-arithmetic output.
It is not necessary for equality after digitization or on degenerate drives.
"""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import numpy as np

@dataclass(frozen=True)
class Class:
    count:int
    union:int
    common:int
    @property
    def mixed(self):return self.common^self.union
    def absorb(self,other):
        if not other.count:return self
        if not self.count:return other
        return Class(self.count+other.count,self.union|other.union,self.common&other.common)
    def set_bit(self,j):
        if not self.count:return self
        return Class(self.count,self.union|(1<<j),self.common|(1<<j))

EMPTY=Class(0,0,0)

def weights(lengths,code,L):
    """Denominator per timestamp; zero codes omitted/zero-weight."""
    if L<2 or len(lengths)<2 or not 0<=code<1<<(len(lengths)-1) or min(lengths)<1:raise ValueError
    y=[(int(code)>>j)&1 for j in range(len(lengths))]
    idx=np.repeat(y,lengths)
    def get(arr):
        keep=[np.flatnonzero(arr==k)[-L:] for k in range(2)]
        denom=sum(len(a)>0 for a in keep)
        result=np.zeros(len(arr),int)
        for a in keep:result[a if len(a)==L else a[:-1]]=len(a)*denom
        return result
    return get(idx[:-lengths[-1]]),get(idx)

def histogram(d,L):
    h=Counter()
    k=2 if min(d)>0 else 1
    for n in d:
        if n>1:h[k*n]+=n-int(n<L)
    return h

def spans(lengths,weight):
    if sum(lengths)!=len(weight):raise ValueError('Timestamp mismatch')
    result=[]
    for a in np.split(weight,np.cumsum(lengths)[:-1]):
        i=np.flatnonzero(a)
        if not len(i):
            result.append(None)
        else:
            begin,end=int(i[0]),int(i[-1]+1)
            den=int(a[begin])
            if den<=0 or not np.all(a[begin:end]==den):raise ValueError('Not a uniform interval')
            result.append((begin,end,den))
    return result

def predict(n,existing,d,k,L):
    # A packet is prepended. Only its suffix can enter. For a partially
    # filled queue its last tick is pending if this is the newest packet.
    keep=min(n,d-existing);end=n-int(existing==0 and d<L)
    return (n-keep,end,k*d) if n-keep<end else None

def compatible(lengths,L,before,after):
    """Compute the entire joint class from integer coefficients, without labels."""
    lengths=tuple(map(int,lengths))
    if min(lengths)<1 or len(lengths)<2 or L<2:raise ValueError
    anchor=lengths[-1];n=len(lengths)-1
    first=spans(lengths[:-1],before);second=spans(lengths,after)
    h0=Counter(map(int,before));h0.pop(0,None)
    h1=Counter(map(int,after));h1.pop(0,None)
    possibilities={0,1}
    for den in h0:
        if den<=L:possibilities.add(den)
        if den%2==0 and den//2<=L:possibilities.add(den//2)
    result=EMPTY
    for a in possibilities:
        for b in possibilities:
            d=a,b
            if not max(d) or histogram(d,L)!=h0:continue
            e=min(L,a+anchor),b
            if histogram(e,L)!=h1:continue
            k=1+int(min(d)>0);h=1+int(min(e)>0)
            if predict(anchor,0,e[0],h,L)!=second[-1]:continue
            @lru_cache(None)
            def dp(j,i0,i1):
                if j<0:return Class(1,0,0) if (i0,i1)==d else EMPTY
                if i0==i1==L:return Class(1<<(j+1),(1<<(j+1))-1,0)
                size=lengths[j];out=EMPTY
                for s,i in enumerate((i0,i1)):
                    if d[s]<L and i+size>d[s]:continue
                    if predict(size,i,d[s],k,L)!=first[j]:continue
                    shifted=i if s else min(i+anchor,L)
                    if predict(size,shifted,e[s],h,L)!=second[j]:continue
                    z=min(i+size,L)
                    if s:q=dp(j-1,i0,z).set_bit(j)
                    else:q=dp(j-1,z,i1)
                    out=out.absorb(q)
                return out
            result=result.absorb(dp(n-1,0,0))
            dp.cache_clear()
    return result
