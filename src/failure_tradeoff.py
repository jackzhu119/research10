"""Compare fixed designs over the full probability of a known single loss.

Let (a,b) be intact and conditional-on-loss mean utility. At an exogenous
recording-level loss probability r shared by all methods, expected credit
is a+r*(b-a). In the robust scenario b is each device's own worst fixed
missing site. This is a lower-envelope utility for each policy, not a
worst-case difference between policies evaluated on a common failure.
No failure rate or electrode dependence is inferred from simulated loss.
"""
from fractions import Fraction
import numpy as np


def interval(curve,others):
    """Closed set of r in [0,1] where curve >= all comparison lines.
    Input values are exact rationals. Return None for the empty set.
    """
    a,b=map(Fraction,curve);lo=Fraction(0);hi=Fraction(1)
    if not 0<=a<=1 or not 0<=b<=1:
        raise ValueError('Expected probabilities')
    for u,v in others:
        u,v=Fraction(u),Fraction(v)
        if not 0<=u<=1 or not 0<=v<=1:raise ValueError('Expected probabilities')
        delta=a-u;slope=(b-v)-delta
        if not slope:
            if delta<0:return None
        elif slope>0:lo=max(lo,-delta/slope)
        else:hi=min(hi,-delta/slope)
        if lo>hi:return None
    return lo,hi


def envelope(lines):
    """All optimal sets including singleton ties and coincident policies."""
    if not lines:raise ValueError('No candidate policies')
    out={k:interval(p,lines.values())for k,p in lines.items()}
    # Independent check with every pairwise intersection and intervening midpoint.
    turns={Fraction(0),Fraction(1)}
    values={k:tuple(map(Fraction,p))for k,p in lines.items()}
    for a,b in values.values():
        for c,d in values.values():
            h=b-a-d+c
            if h and 0<(c-a)/h<1:turns.add((c-a)/h)
    v=sorted(turns)
    for r in [*v,*[(x+y)/2 for x,y in zip(v,v[1:])]]:
        s={k:(1-r)*a+r*b for k,(a,b)in values.items()}
        if {k for k,z in s.items()if z==max(s.values())}!={k for k,t in out.items()if t and t[0]<=r<=t[1]}:
            raise ArithmeticError('Incorrect best-policy interval')
    return out


def mean_pair(y):
    """Reconstruct bounded-denominator visit-averaged fractions separately
    for each participant only for discrete task credits. Not for real scores.
    """
    q=np.array(y,float)
    if q.ndim!=2 or q.shape[0]==0 or q.shape[1]!=2 or not np.isfinite(q).all():
        raise ValueError('Expect two endpoints per person')
    def rational(x):
        a=Fraction(float(x)).limit_denominator(10**7)
        if abs(float(a)-x)>1.e-12 or a<0 or a>1:raise ValueError('Not a bounded credit')
        return a
    return tuple(sum(map(rational,z),Fraction(0))/len(z)for z in q.T)
