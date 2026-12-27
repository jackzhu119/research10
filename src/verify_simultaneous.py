"""Small finite designs: independent all-split enumeration against S554."""
from math import comb
import numpy as np
import pandas as pd
from first_order import tab
from simultaneous import empirical,expected,opportunity


def run():
    rng=np.random.default_rng(554)
    data=[]
    for d,m,k in [(1,3,4),(1,4,3),(2,2,3),(2,3,3)]:
        for h in range(1,k+1):
            for j in range(16):
                n=d*m*k
                ix=rng.permutation(n).reshape(d,m,k)
                y=rng.integers(m,size=d)
                G=np.triu(rng.random((n,n))<j/16,1);G=G|G.T
                s=rng.integers(-2,3,size=n)if j%2 else rng.normal(size=n)
                beta=1. if j%2 else -1.5
                a=expected(ix,y,h,G,s,beta)
                prior=opportunity(ix,y,h,G)
                assert abs(prior-a[0])<1.e-12
                b=empirical(ix,y,h,G,s,beta,draws=None)
                np.testing.assert_allclose(a,b,rtol=1.e-12,atol=1.e-12)
                p=rng.permutation(n)
                z=expected(np.argsort(p)[ix],y,h,G[p][:,p],s[p],beta)
                np.testing.assert_allclose(z,a,rtol=1.e-12,atol=1.e-12)
                if h==k or j==0:
                    np.testing.assert_allclose(a[0],1/m**d)
                    np.testing.assert_allclose(a[1],a[2])
                data.append(dict(axes=d,options=m,runs=k,held=h,assignments=comb(k,h)**(d*m),error=max(abs(a-b)),law=abs(b[0]-prior)))
    q=pd.DataFrame(data)
    r=q.groupby(['axes','options','runs','held']).agg(cases=('error','size'),exhaustive=('assignments','sum'),
                   maximum=('error','max'),law_error=('law','max')).reset_index()
    tab(554,'validation',r)
    print('cases',len(q),'splits',q.assignments.sum(),'largest absolute error',q.error.max())


if __name__=='__main__':run()
