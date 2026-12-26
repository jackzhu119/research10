"""Independent consistency checks for S298. No draws from continuous noise."""
from pathlib import Path
from fractions import Fraction
from itertools import product
from math import prod,factorial
from collections import Counter
import numpy as np
import pandas as pd
from symmetric_views import expanded,design,even_indices,table,orbit,mixed_difference

dest=Path(__file__).resolve().parents[1]/'results/S298'

def certificate(n):
    """Expand product of all factors (1-s.w) in integer arithmetic."""
    empty=(0,)*n
    q=Counter({empty:1})
    for s in product((-1,1),repeat=n):
        u=q.copy()
        for a,c in q.items():
            for i,j in enumerate(s):
                b=list(a);b[i]+=1
                u[tuple(b)]-=c*j
        q=Counter({a:y for a,y in u.items()if y})
    assert q[empty]==1 and max(map(sum,q))==2**n
    assert all(not any(i%2 for i in a)for a in q)
    for w in [(1,)+(0,)*(n-1),(2-n,)+(1,)*(n-1)]:
        assert sum(c*prod(i**j for i,j in zip(w,a))for a,c in q.items())==0
    return q

def sign_average(n,d):
    # Independent vector sign flips, different sizes and common mean.
    z=(2,-1)
    e=[(i+2,3-i*i)for i in range(n)]
    signs=list(product((-1,1),repeat=n))
    weights=expanded(n,d)
    def f(x,y):return (2*x+3*y)**d+x**(d//2)*y**(d-d//2)+x**max(0,d-1)-4*y+17
    result=Fraction(0)
    for w,a in weights:
        for s in signs:
            x,y=[z[i]+sum(w[j]*s[j]*e[j][i]for j in range(n))for i in range(2)]
            result+=a*f(x,y)/len(signs)
    assert result==f(*z)
    return result

def enumerate_all():
    dest.mkdir(exist_ok=True)
    rows=[];weights=[];checks=[]
    for n in range(1,5):
        d0=2**n
        q=certificate(n)
        fd=mixed_difference(lambda t:t**d0,0,[1]*d0)
        assert fd==factorial(d0)
        for d in range(1,d0+1):
            m,nodes,V,b=table(n,d)
            rank=len(V.rref()[1])
            augmented=len(V.row_join(b).rref()[1])
            assert (rank==augmented)==(d<d0)
            data=dict(views=n,degree=d,rows=V.rows,columns=V.cols,rank=rank,
                      augmented=augmented,possible=rank==augmented)
            if d<d0:
                g=expanded(n,d)
                # Sum exact signed moments against unsymmetrized exponents.
                for a in even_indices(n,d):
                    val=sum(u*prod(wi**ai for wi,ai in zip(w,a))for w,u in g)
                    assert val==int(not any(a))
                data.update(evals=len(g),weight_l1=float(sum(abs(u)for _,u in g)),
                            maximum=float(max(abs(u)for _,u in g)))
                if d%2==1:
                    for w,u in design(n,d)[1]:
                        weights.append(dict(views=n,degree=d,denominator=m,numerators=' '.join(map(str,w)),
                               count=len(orbit(w)),per_evaluation=str(u)))
            rows.append(data)
        checks.append(dict(views=n,boundary=d0,terms=len(q),difference=fd,sign_test=d0-1,
                                 value=int(sign_average(n,d0-1))))
    for name,A in [('degrees',rows),('weights',weights),('boundary',checks)]:
        pd.DataFrame(A).to_csv(dest/(name+'.csv'),index=False)
    print(pd.DataFrame(rows).query('degree%2==1 or not possible').round(3).to_string(index=False))
    print(pd.DataFrame(checks).to_string(index=False))
if __name__=='__main__':enumerate_all()
