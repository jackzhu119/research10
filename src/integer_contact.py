"""Exact integer tally of single-axis held choices, independent of S560.

There are (m!)^K stimulus schedules and K^m choices of held repetitions.
Keep integer multiplicities throughout the counting process. This neither
constructs conditional moment polynomials nor uses probability inversion.
"""
from collections import Counter
from functools import lru_cache
from fractions import Fraction
from math import comb,factorial,perm,lcm
import numpy as np


def placements(graph,m):
    """Count all training-positive placements grouped by remaining free slots.

    Adjacent-rotation contact is allowed. Scan with a two-placement boundary.
    Consecutive histories reaching the same boundary may be added when the
    histograms of already determined free capacities are the same.
    """
    z=np.asarray(graph)
    if z.ndim!=2 or len(z)!=z.shape[1]or not len(z)or z.dtype!=bool or not isinstance(m,int)or m<2 or len(z)%m:
        raise ValueError('square graph and complete rotations')
    if z.diagonal().any()or np.any(z!=z.T):raise ValueError('expected simple undirected graph')
    i,j=np.nonzero(z)
    if np.any(abs(i//m-j//m)>1):raise ValueError('nonlocal graph')
    k=len(z)//m
    # Diagonal excludes the actual training location from possible slots.
    closed=np.logical_or(z,np.eye(len(z),dtype=bool))
    masks=[]
    for h in range(k):
        u=closed[:,h*m:(h+1)*m]
        masks.append([int.from_bytes(np.packbits(row,bitorder='little').tobytes(),'little')for row in u]+[0])
    counts=Counter()
    for held in range(k):
        states={(-1,-1,(),-1):1}
        for h in range(k+1):
            new=Counter()
            candidates=(-1,)if h in (held,k)else range(h*m,h*m+m)
            mask=masks[h-1]
            for (prev,cur,hist,free),ways in states.items():
                covered=mask[prev]|mask[cur]
                for nxt in candidates:
                    if h==0:
                        key=(cur,nxt,hist,free)
                    else:
                        left=m-(covered|mask[nxt]).bit_count()
                        if h-1==held:key=(cur,nxt,hist,left)
                        else:key=(cur,nxt,tuple(sorted((*hist,left))),free)
                    new[key]+=ways
            states=new
        for (_,_,slots,free),v in states.items():
            if len(slots)!=k-1 or not 0<=free<=m:raise ArithmeticError('rotation count')
            counts[(slots,free)]+=v
    if sum(counts.values())!=k*m**(k-1):raise ArithmeticError('training count')
    return counts


@lru_cache(maxsize=16384)
def rivals(n,free):
    """Ways to assign all n rivals' positions and one held rotation per rival.

    At each rotation select l among the u unallocated rivals to hold there.
    Of these, select s to be free. Place each subcollection by injections
    and permute all remaining identities without any further restrictions.
    """
    states={(n,0):1}
    for a in free:
        new=Counter()
        for (u,q),total in states.items():
            for l in range(u+1):
                base=total*comb(u,l)*factorial(n-l)
                for s in range(max(0,l-(n-a)),min(a,l)+1):
                    new[u-l,q+s]+=base*comb(l,s)*perm(a,s)*perm(n-a,l-s)
        states=new
    result=tuple(states[0,q]for q in range(n+1))
    if sum(result)!=factorial(n)**len(free)*len(free)**n:raise ArithmeticError('rival count')
    return result


def certificate(graph,options):
    """Exact top-one and complete joint table. Rows index target safety."""
    m=int(options);k=len(graph)//m if m else 0
    hist=placements(graph,m)
    tally=[[0]*m for _ in range(2)]
    for (slots,a),total in hist.items():
        for safe,choices in [(0,m-a),(1,a)]:
            if not choices:continue
            values=rivals(m-1,tuple(sorted((*slots,a-safe))))
            for s,v in enumerate(values):
                tally[safe][s]+=total*choices*v
    unit=lcm(*range(1,m+1))
    size=factorial(m)**k*k**m
    if sum(map(sum,tally))!=size:raise ArithmeticError('wrong full count')
    credit=tally[0][0]*(unit//m)+sum(n*(unit//(1+r))for r,n in enumerate(tally[1]))
    fraction=Fraction(credit,unit*size)
    return dict(cases=size,credits=credit,unit=unit,numerator=fraction.numerator,
           denominator=fraction.denominator,histograms=len(hist),tally=tally)
