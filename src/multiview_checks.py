"""Numerical certificates, no selected symbols or waveforms required."""
from pathlib import Path
from itertools import permutations
import numpy as np
import pandas as pd
import sys
from multiview import product,spell_contrast,group_residual
from orientation import geometry
from response_pairs import bank
root=Path(__file__).resolve().parents[1]/'results/S292'

def info(w):
    return dict(candidates=len(w.weights),lower=w.lo,upper=w.hi,uniform=w.uniform,
       delta=w.hi-w.lo,missing=int((np.stack(w.lengths)==0).any(0).sum()),
       weakest_view=np.min(w.lengths))
def ideal():
    cases=[]
    for k in range(2,9):
        theta=2*np.pi*np.arange(k)/k
        poly=np.stack([np.cos(theta),np.sin(theta)])
        for name,U,d in [('simplex',np.eye(k)-1/k,(1,2,3)),('polygon',poly,range(1,k+2,2))]:
            for degree in d:
                w=product([U]*degree)
                cases.append(dict(family=name,k=k,degree=degree,**info(w)))
                if name=='polygon'and (k%2==0 or degree<k):assert w.hi<1.e-6
                if name=='polygon'and k==degree:np.testing.assert_allclose(w.lo,2.**((1-k)/2),atol=1.e-7)
                if name=='simplex':np.testing.assert_allclose(w.lo,np.sqrt(max(0,(1+(k-1)*(-1/(k-1))**degree)/k)),atol=1.e-7)
        if k<=5:
            u=np.stack([geometry(k,p)for p in permutations(range(k))]).T
            for degree in (1,2,3):
                w=product([u]*degree)
                cases.append(dict(family='permutation',k=k,degree=degree,**info(w)))
                if k>=3 and degree==3:np.testing.assert_allclose(w.lo,(k-1)**(-1.5),atol=1.e-7)
    return pd.DataFrame(cases)
def example(base):
    q=[]
    for key,x in bank(base,'spell17').items():
        B=x.B.astype(float)
        m=group_residual(B,B.sum(1))
        np.testing.assert_allclose(m.sum(1),0,atol=1.e-10)
        for order in [2,3]:
            h=spell_contrast(B,order)
            q.append(dict(audit_index=int(key[1:]),degree=order,**info(h)))
            np.testing.assert_allclose(h.scalar(h.units),h.responses,atol=1.e-11)
    return pd.DataFrame(q)
if __name__=='__main__':
    d=ideal();d.to_csv(root/'ideal.csv',index=False)
    print(d.query("family=='polygon' and k%2==1").groupby('k').lower.max())
    t=example(Path(sys.argv[1]));t.to_csv(root/'speller.csv',index=False)
    print(t.groupby('degree').agg({'lower':['min','median','max'],'uniform':['min','median','max'],'delta':'max','missing':'sum'}).to_string())
