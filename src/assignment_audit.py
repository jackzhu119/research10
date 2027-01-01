"""Exact assignment upper tail for a modest number of repeated prescriptions.

Integer credits only, under uniform permutation of the columns. Duplicated
recommendations are counted with their multiplicities. Row order affects cost
but not the result. Intended for small alphabets, not dense unique columns.
"""
from collections import Counter
from functools import lru_cache
from math import factorial,prod,gcd
import numpy as np

# Previous public interface for the independent S478 repeated-symbol audit.
from p3_assignment import constraints,options,votes,certify,credit,fraction


def compact(a):
    """Remove row constants, then put unusual denominators first."""
    w=np.asarray(a)
    if w.dtype.kind not in 'iu' or w.ndim!=2 or w.shape[0]!=w.shape[1] or not len(w):
        raise ValueError('Need nonempty square integer scores')
    c=Counter(map(tuple,w.T.tolist()))
    counts=tuple(c.values())
    rows=[]
    for z in zip(*c):
        rows.append(tuple(t-min(z)for t in z))
    return counts,rows,sum(int(w[i,i])-min(r)for i,r in enumerate(w.tolist()))


def arrange(rows,first):
    """Break ties between easy-to-factor suffixes by score spread."""
    # Grow the final suffix from rows sharing large common factors.
    g=0;out=[];remaining=list(rows)
    while remaining:
        r=max(remaining,key=lambda z:(gcd(g,*z),-max(z)if first else max(z),z))
        remaining.remove(r);out.append(r);g=gcd(g,*r)
    return out[::-1]


def assignment_tail(matrix,alternative=False):
    """Exact inclusive tail, number of equal assignments and exact denominator.
    The alternate pass counts the opposite tail with negated row contrasts
    and a different ordering. All tabulated counts are arbitrary integers.
    """
    counts,rows,target=compact(matrix)
    n=len(rows)
    repeat=prod(factorial(t)for t in counts)
    total=factorial(n)//repeat
    if alternative:
        target=sum(map(max,rows))-target
        rows=[tuple(max(z)-v for v in z)for z in rows]
    rows=arrange(rows,not alternative)
    step=[0]*(n+1)
    for k in range(n-1,-1,-1):
        step[k]=gcd(step[k+1],*rows[k])

    @lru_cache(None)
    def state(left):
        """Child transitions and tight interval of possible integer totals."""
        if not any(left):return (),0,0,1
        r=rows[n-sum(left)]
        moves=[];num=0
        for i,v in enumerate(left):
            if not v:continue
            c=left[:i]+(v-1,)+left[i+1:]
            _,low,high,pop=state(c)
            num+=pop
            moves.append((r[i],c,r[i]+low,r[i]+high,pop))
        return tuple(moves),min(t[2]for t in moves),max(t[3]for t in moves),num

    def count(left,need):
        children,lo,hi,num=state(left)
        if need<=lo:return num
        if need>hi:return 0
        d=step[n-sum(left)]
        return memo(left,((need+d-1)//d)*d)

    @lru_cache(None)
    def memo(left,need):
        ans=0
        for x,c,lo,hi,pop in state(left)[0]:
            if need<=lo:ans+=pop
            elif need<=hi:ans+=count(c,need-x)
        return ans

    if state(counts)[3]!=total:raise ArithmeticError('Assignment mass mismatch')
    inclusive=count(counts,target)
    strict=count(counts,target+1)
    equal=inclusive-strict
    at_least=total-strict if alternative else inclusive
    if not 0<equal<=at_least<=total:raise ArithmeticError('Invalid observed mass')
    size=memo.cache_info().currsize
    memo.cache_clear();state.cache_clear()
    return dict(users=n,classes=len(counts),allocations=total,at_least=at_least,equal=equal,
                p=at_least/total,states=size)
