"""S304. Check the full partition spaces and a construction on disjoint controls."""
from pathlib import Path
from itertools import combinations,product,permutations
from collections import defaultdict
from math import prod
import numpy as np
import pandas as pd
from replicate_budget import *
from trial_moment import terms
from gain_orientation import residual,fifth
out=Path(__file__).resolve().parents[1]/'results/S304'

def run():
    out.mkdir(exist_ok=True)
    rows=[]
    for d in range(2,7):
        for m in range(1,d+1):
            for t in range(2,d+1):
                rows.append(survey(d,t,m))
    for d in [4,5,6]:
        for m in range(2,d+1):
            for h in range((d+m-1)//m,d):
                t=min(d,h+(d+m-1)//m)
                rows.append(survey(d,t,m,h))
    q=pd.DataFrame(rows)
    q.to_csv(out/'survey.csv',index=False)
    print('spaces',len(rows),'T<bound gaps',len(q[q.missing>0]))
    print(q[q.missing>0].to_string(index=False))

def form(t):
    # Coefficients for ordered trial tuples corresponding to
    # two x slots and three y slots. Symmetrize the slots sharing items.
    q=defaultdict(lambda:sy.S.Zero)
    D=t*(t-1)*(t-2)
    for w,h in terms().items():
        a=tuple(i for k in [0,1]for i,e in enumerate(w)for _ in range(e[k]))
        for first in permutations(a[:2]):
            for last in permutations(a[2:]):q[recode(first+last)]+=sy.Rational(D*h,12*972*t**3)
    lab=columns(5,t,3,3)
    assert all(i in lab for i in q)
    assert constraints(lab)*sy.Matrix([q[z]for z in lab])==sy.zeros(constraints(lab).rows,1)
    return {a:b for a,b in q.items()if b}

def reference():
    # A separate, non-optimal direct edge-color construction.
    rng=np.random.default_rng(81304)
    t=5;k=3
    z=rng.normal(size=(t,k));z-=z.mean(-1,keepdims=True)
    f=form(t);theta=fifth(residual(z))
    a=z[None]+rng.normal(size=(3,1,k))
    values=[]
    for main in permutations(range(t),3):
        controls=tuple(sorted(set(range(t))-set(main)))
        e=sum(kernel(f,3,3,main,controls,a,(i,i,j,j,j))for i in range(k)for j in range(k))
        values.append(e)
    np.testing.assert_allclose(np.mean(values),theta,atol=1.e-12)
    data=[]
    for d in range(2,9):
        n=0
        for m in range(2,d+1):
            for z in columns(d,d,m,d):
                v=tuple(d+i//m for i in range(d))
                c=color(z,v,m)
                assert max(c)<m
                assert len(set(zip(c,z)))==len(set(zip(c,v)))==d
                n+=1
        data.append(dict(d=d,colorings=n))
    pd.DataFrame(data).to_csv(out/'colorings.csv',index=False)
    print('colored',sum(r['colorings']for r in data),theta,np.mean(values))
    pd.DataFrame([dict(trials=t,items=k,terms=len(f),ordered_subsets=len(values),target=theta,
                      average=np.mean(values),error=abs(theta-np.mean(values)))]).to_csv(out/'kernel.csv',index=False)
if __name__=='__main__':run();reference()
