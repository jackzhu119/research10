"""S269. Exact causal retrieval from past emissions on repeated factorial schedules.

There are m cells, each with k directions. A permutation of the mk
distinct pairs is replayed. Number the slots by first occurrence.
For visited slots the cell has already been observed. A list of possible
directions is refined after every early response. For each cell extend
its r_j visited rows with k-r_j unrestricted ghost rows. Perfect
matchings of these k rows to k directions induce every legal partial
assignment equally often, by a constant factor (k-r_j)!. Thus no product
of the sets of matchings has to be enumerated. Once directions on
visited slots are fixed, all (mk-r)! suffixes remain admissible.

A real row is fixed iff its matched edge is on no alternating cycle
relative to one perfect matching, including ghost rows. Indeed two
matchings differ by disjoint alternating cycles, and flipping such a
cycle is sufficient. A new slot can have any unused pair, with its
probability under the uniform surviving permutation equal to the chance
the pair is assigned to a ghost divided by mk-r. All listed possibilities
are realizable. Under timing alone with no directional restrictions, a
within-cell permutation of the k directions acts transitively on every
possible role, so every direction probability is exactly 1/k. This is
conditional on the model treating availability as a fixed query schedule,
not on a response process which could reveal a hidden direction via
dropouts. Feedback itself may reveal the label. No neural attribution.
"""
from functools import lru_cache
from itertools import permutations
from math import factorial
import numpy as np

@lru_cache(maxsize=16384)
def match(k,masks):
    """Counts, row marginals and unused-direction probabilities."""
    r=len(masks)
    if not 1<=k<=7 or r>k or any(not 0<v<1<<k for v in masks):raise ValueError
    possible=[p for p in permutations(range(k)) if all((v>>p[j])&1 for j,v in enumerate(masks))]
    if not possible:raise ValueError('infeasible directional matching')
    a=np.asarray(possible);P=np.eye(k)[a].mean(axis=0)
    # Contract a matched edge into a vertex. Arcs i->j mark possible
    # replacements of row i by the direction currently matched to j.
    full=masks+((1<<k)-1,)*(k-r)
    h=np.array([[bool(u&(1<<d))for d in possible[0]] for u in full])
    graph=h.copy()
    for j in range(k):graph|=graph[:,j,None]&graph[j,None,:]
    flexible=((graph&graph.T).sum(1)>1)
    np.testing.assert_array_equal(flexible,(P>0).sum(1)>1)
    return len(possible)//factorial(k-r),P[:r],P[r:].sum(0)

class Filter:
    def __init__(self,m=4,k=4,*,balance=True):
        if not 1<=m or not 1<=k<=7:raise ValueError
        self.m,self.k=m,k
        self.lists=[[]for _ in range(m)]
        self.place={}
        self.balance=balance
    def rules(self,cell):
        masks=tuple(self.lists[cell])
        if self.balance:return match(self.k,masks)
        p=np.array([[(mask>>j)&1 for j in range(self.k)]for mask in masks],float).reshape(-1,self.k)
        if np.any(p.sum(1)==0):raise ValueError
        return int(np.prod(p.sum(1))),p/p.sum(1,keepdims=True),np.full(self.k,1-len(p)/self.k)
    def count(self):
        n=self.m*self.k-len(self.place)
        if not self.balance:raise ValueError('distinct count for permutation model only')
        r=factorial(n)
        for j in range(self.m):r*=self.rules(j)[0]
        return r
    def forecast(self,slot):
        if not 0<=slot<self.m*self.k:raise ValueError
        if slot in self.place:
            j,r=self.place[slot]
            p=np.zeros((self.m,self.k));p[j]=self.rules(j)[1][r]
            return p
        remaining=self.m*self.k-len(self.place)
        return np.stack([self.rules(j)[2] for j in range(self.m)])/remaining
    def observe(self,slot,cell,mask):
        if not 0<=slot<self.m*self.k or not 0<=cell<self.m or not 0<mask<1<<self.k:raise ValueError
        masks=self.lists[cell];known=slot in self.place
        if known:
            j,r=self.place[slot]
            if j!=cell:raise ValueError('cell conflict')
            nxt=masks.copy();nxt[r]&=mask
        else:
            r=len(masks);nxt=masks+[mask]
        if len(nxt)>self.k or min(nxt)==0:raise ValueError('conflicting emissions')
        if self.balance:match(self.k,tuple(nxt))
        self.place[slot]=(cell,r);self.lists[cell]=nxt

def reverse(d):
    return (d+2)%4
def response(direction,ok,returning):
    if ok==0:return 15
    if direction not in range(1,5) or ok not in (-1,1):raise ValueError
    i=direction-1
    if returning:i=reverse(i)
    return (1<<i) if ok>0 else 15^(1<<i)
