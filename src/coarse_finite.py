"""S204. Independent finite checks for all costs, timeouts, paths and unseen times."""
from pathlib import Path
from fractions import Fraction as F
from itertools import combinations_with_replacement,product
import sys
import numpy as np
import pandas as pd
from coarse_graph import test_curve,masses,flow_price,solve,certify,information
from coarse_time import frontier,log_certificate
from target_bounds import dual

def graph_of(x,y,d):
    x,y=np.asarray(x),np.asarray(y)
    with np.errstate(invalid='ignore'):
        return (np.abs(x[:,None]-y)>=d)|np.isinf(x[:,None])|np.isinf(y)

def all_sets(p,q,e):
    a,b,T=masses(p,q)
    return [(sum(w for k,w in zip(I,a) if k),sum(v for j,v in enumerate(b) if any(k and e[i,j] for i,k in enumerate(I)))) for I in product([0,1],repeat=len(p))]

def compare(blocks,points):
    # Piecewise linear curve >= every line between consecutive breakpoints
    # iff true at all endpoints. Maximums coincide if every active line
    # occurs among cuts at every kink and at one point within each interval.
    assert sum(a for a,b in blocks)==sum(b for a,b in blocks)
    prices=sorted({F(a,b) for a,b in blocks if b}|{F(0),F(1)})
    prices=prices+[(a+b)/2 for a,b in zip(prices,prices[1:])]+[prices[-1]+1]
    for t in prices:
        n=t.numerator;d=t.denominator
        target=max(d*a-n*b for a,b in points)
        if test_curve(blocks,n,d)!=target:raise ArithmeticError('Mismatch')
    return len(prices)

def arbitrary(r,c):
    count=0;prices=0;flows=0
    p=[2*i+1 for i in range(r)];q=[3*(c-i) for i in range(c)]
    for z in product([0,1],repeat=r*c):
        e=np.reshape(z,(r,c)).astype(bool)
        leaves=solve(p,q,e)
        blocks=certify(leaves,p,q,e)
        prices+=compare(blocks,all_sets(p,q,e))
        for a,b in [(1,1),(3,5),(7,2)]:
            assert flow_price(p,q,e,a,b)==test_curve(blocks,a,b)
            flows+=1
        count+=1
    return dict(rows=r,columns=c,relations=count,prices=prices,fixed_flows=flows)

def timed(m,n):
    counts=prices=tv=0;err=0.
    atoms=[0,1,3,np.inf]
    full=[0,1,2,3,4,5,6,7,8,np.inf]
    for d in range(5):
        allowed=graph_of(full,full,d)
        for x,y in product(combinations_with_replacement(atoms,m),combinations_with_replacement(atoms,n)):
            t=frontier(x,y,d)
            prices+=compare(t.blocks(),all_sets([1]*m,[1]*n,graph_of(x,y,d)))
            f,g=t.scores(full,full)
            assert (f[:,None]<=g)[allowed].all()
            err=max(err,abs(log_certificate(*t.scores(x,y))-t.info()))
            if m==n:
                assert t.value()==n*dual(x,y,d)[0]
                tv+=1
            counts+=1
    assert err<1.e-12
    return dict(rows=m,columns=n,cases=counts,prices=prices,equal_tv=tv,info_max_error=err)

def random_cases(reps=200):
    rng=np.random.default_rng(204)
    out=[]
    for draw in range(reps):
        m,n=rng.integers(2,50,size=2)
        x,y=[np.r_[rng.integers(0,100,size=k),np.inf] for k in (m,n)]
        d=int(rng.integers(0,75))
        a,b=np.unique(x,return_counts=True);c,f=np.unique(y,return_counts=True)
        allowed=graph_of(a,c,d)
        blocks=certify(solve(b,f,allowed),b,f,allowed)
        t=frontier(x,y,d)
        z=sorted({F(i,j) for i,j in blocks+t.blocks() if j}|{F(0),F(1)})
        for r in z:
            assert test_curve(blocks,r.numerator,r.denominator)==t.value(r.numerator,r.denominator)
        full=np.r_[np.arange(110),np.inf];lo,hi=t.scores(full,full)
        assert (lo[:,None]<=hi)[graph_of(full,full,d)].all()
        err=abs(t.info()-information(blocks));assert err<1.e-12
        out.append(dict(draw=draw,rows=m+1,columns=n+1,d=d,prices=len(z),info_error=err))
    return out

def run(dest):
    dest.mkdir(exist_ok=True,parents=True)
    graphs=[arbitrary(i,j) for i,j in product(range(1,4),repeat=2)]
    times=[timed(i,j) for i,j in product(range(1,5),range(1,4))]
    for k,v in [('arbitrary',graphs),('timed',times),('random',random_cases())]:
        d=pd.DataFrame(v);d.to_csv(dest/(k+'.csv'),index=False)
        print(k,dict(d.sum()))
if __name__=='__main__':run(Path(sys.argv[1]))
