"""S110. Exact prompt-order inversion modulo the symmetries of the controller.
No part of a recorded prompt sequence is used by the decoder.
"""
from functools import lru_cache
from itertools import permutations
from math import prod
import numpy as np

@lru_cache(maxsize=6)
def options(route,first):
    if route not in ('H','HH','HV'):raise ValueError('Unsupported memory route')
    w=2*len(route)
    allowed=[]
    for p in permutations(range(1,w+1)):
        if first and p.index(1)>p.index(2):continue
        if (route=='HH' or (route=='HV' and first)) and p.index(3)>p.index(4):continue
        allowed.append(p)
    a=np.array(allowed,dtype=np.int64);a.flags.writeable=False
    return a

def canonical(labels,route):
    """For validation only. Require complete, aligned permutation packets."""
    q=np.asarray(labels)
    w=2*len(route)
    if q.ndim!=1 or not len(q) or len(q)%w or np.any(np.sort(q.reshape(-1,w))!=np.arange(1,w+1)):
        return None
    result=q.copy()
    for left in ([1,3] if route=='HV' else [1]):
        if np.flatnonzero(q==left)[0]>np.flatnonzero(q==left+1)[0]:
            result[q==left]=left+1;result[q==left+1]=left
    if route=='HH':
        result[np.isin(q,[3,4])]=np.tile([3,4],len(q)//4)
    return result

def enumerate_clocks(clock,chunk=32768):
    """Yield every candidate compatible with the complete packets.
    The chunk controls RAM only. Terminal labels after the last packet remain
    dummy values because an additional singleton can never affect its own clock.
    """
    w=len(clock.route)*2
    n=len(clock.n);stop=n-n%w
    if not (stop>0 and n-stop<2):raise ValueError('Use complete packets with at most one trailing observation')
    if chunk<24:raise ValueError('Chunk must allow a complete permutation family')
    def walk(pool,first):
        pp=options(clock.route,first==0)
        limit=chunk//len(pp)
        for i in range(0,len(pool),limit):
            parents=pool[i:i+limit]
            rows=np.repeat(parents,len(pp),axis=0)
            rows[:,first:first+w]=np.tile(pp,(len(parents),1))
            # At most one additional event beyond the last complete packet.
            end=first+w if first+w<stop else n
            mismatch=clock.mismatch(rows,first,end)
            valid=mismatch>=first+w
            if first+w==stop:
                yield len(rows),rows[valid,:stop],mismatch[valid]==n
            else:
                yield len(rows),None,None
                if valid.any():yield from walk(rows[valid],first+w)
    yield from walk(np.ones((1,n),dtype=np.int64),0)

def potential(route,length):
    return prod(len(options(route,k==0)) for k in range(length//(2*len(route))))

class Possibilities:
    def __init__(self,size):
        self.masks=np.zeros(size,dtype=np.uint8)
        self.count=0
    def add(self,orders):
        if not len(orders):return
        self.count+=len(orders)
        self.masks|=np.bitwise_or.reduce((1<<orders).astype('u1'),axis=0)
    def positions(self):
        p=np.zeros(len(self.masks),int)
        for i in (1,2,3,4):p[self.masks==1<<i]=i
        return p
def decode(clock,chunk=32768):
    w=2*clock.dim;n=len(clock.n);h=n-n%w
    a=Possibilities(h);b=Possibilities(h);evaluated=0
    for count,at24,keep in enumerate_clocks(clock,chunk):
        evaluated+=count
        if at24 is not None:
            a.add(at24);b.add(at24[keep])
    assert b.count<=a.count<=potential(clock.route,n)
    return a,b,evaluated
