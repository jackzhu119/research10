"""S589. Deterministic first-sequence count with two target flashes.

An option is an unordered pair of slots. For a fixed target option with
assigned scores a,b it wins against distinct pairs if every other edge
has score sum less than a+b. Equal options sharing that same pair always
tie. Reject accidental numerical ties on different score pairs explicitly.
Count placements of descending negative scores. Those above (a+b)/2 must
be on an independent set. After assigning these, no two remaining scores
can beat the target; their eligible sets are nested, so their count is
the product of the number of free eligible slots at successive steps.
The denominator is 2*(m-2)! given a target, never a new sample size.
"""
from functools import lru_cache
from itertools import combinations
from math import factorial,comb
from fractions import Fraction
import numpy as np


def graph(a):
    u=np.asarray(a)
    if (u.ndim!=2 or u.shape[0]<4 or u.shape[1]<1 or
        not np.isin(u,[0,1]).all()or not (u.sum(0)==2).all()):
        raise ValueError('one pair per option required')
    g=[0]*len(u)
    e=[]
    for x in u.T:
        i,j=map(int,np.flatnonzero(x))
        g[i]|=1<<j;g[j]|=1<<i
        e.append((i,j))
    return tuple(g),tuple(e)


def pattern(positive,other):
    p=sorted(map(float,positive),reverse=True)
    if len(p)!=2:raise ValueError('two positive scores')
    x=p+sorted(map(float,other),reverse=True)
    if not np.isfinite(x).all()or len(x)<4:raise ValueError('scores')
    cutoff=sum(p)
    if not np.isfinite(cutoff):raise ValueError('score overflow')
    # Tie convention of S585. Repeated masks are handled by their multiplicity.
    if any(abs(x[i]+x[j]-cutoff)<=1.e-10 for i,j in combinations(range(len(x)),2)if j>=2):
        raise ValueError('tie between distinct score pairs: continuous score count undefined')
    h=sum(2*z>cutoff for z in x[2:])
    bad=tuple(tuple(j for j in range(i+2)if x[i+2]+x[j]>cutoff)for i in range(len(x)-2))
    return h,bad


def count(g,root,key):
    h,bad=key
    if len(g)!=len(bad)+2:raise ValueError('wrong number of slots')
    taken=list(root)
    full=(1<<len(g))-1

    def visit(i,free):
        if i==h:
            ways=1
            for j in range(i,len(bad)):
                allow=free
                for k in bad[j]:
                    if k>=len(taken):raise AssertionError('negative clique')
                    allow&=~g[taken[k]]
                choices=allow.bit_count()-(j-i)
                if choices<=0:return 0
                ways*=choices
            return ways
        u=free
        for k in bad[i]:u&=~g[taken[k]]
        total=0
        while u:
            w=u&-u;u-=w
            taken.append(w.bit_length()-1)
            total+=visit(i+1,free^w)
            taken.pop()
        return total
    return visit(0,full^(1<<root[0])^(1<<root[1]))


@lru_cache(maxsize=2400)
def probabilities(g,edges,key):
    """Return exact fractions of success and of loss solely from identical masks."""
    from collections import Counter
    hist=Counter(edges)
    den=2*factorial(len(g)-2)
    values={}
    for (i,j),m in hist.items():
        hits=count(g,(i,j),key)+count(g,(j,i),key)
        if not 0<=hits<=den:raise ArithmeticError('multiplicity')
        correct=Fraction(hits,den*m)
        values[i,j]=(correct,correct*(m-1))
    return tuple(values[e]for e in edges)


def row_column(a,b,z):
    """Uniform assignment of n=2(h-1) other scores to row and column slots."""
    if len(z)%2:raise ValueError('even number of other scores required')
    h=len(z)//2
    if max(z)>max(a,b):return Fraction()
    r=sum(float(x)>min(a,b)for x in z)
    return Fraction(comb(h,r),comb(2*h,r))


def estimate(layout,positive,other):
    g,e=graph(layout)
    val=probabilities(g,e,pattern(positive,other))
    return tuple(sum(col,Fraction())/len(e)for col in zip(*val))
