"""S346. Independent marginal kernels, sparse examples and known nuisance laws."""
from itertools import combinations,product
from math import comb
import numpy as np
import pandas as pd
from scipy.linalg import null_space
from measure_source import ROOT
from clean_support import fit,design,target,minimum_cost,full,verify,cycle,simple,rectangle,codes

def analyze(name,x,check=True):
    H=design(x).toarray();y=target(x);n=len(y)
    # A second solution from a basis of all signed cancellations.
    U=null_space(H.T,rcond=1.e-11)
    signal=U.T@y;ok=bool(np.linalg.norm(signal)>1.e-8)
    ours=fit(x)
    assert ok==(ours is not None)
    a=minimum_cost(x)if check else None
    if check:assert ok==(a is not None)
    if ok:
        opt=U@signal/(signal@signal)
        np.testing.assert_allclose(ours,opt,atol=1.e-8)
    return dict(design=name,n=n,rank=n-U.shape[1],kernel=U.shape[1],
        cells=len(set(codes(x))),identified=ok,balanced_cost=n*(ours@ours)if ok else np.nan,
        minimum_cost=np.sum(abs(a))**2 if a is not None else np.nan,
        rectangle=rectangle(x)if n<=90 else None)
def holes():
    y=cycle();c=full(4)
    yield 'six_cycle_times_rectangle',y
    yield 'four_cells_only',np.stack([c[np.flatnonzero(codes(c)==k)[0]]for k in range(4)])
    yield 'missing_one_from_cycle',y[:-1]
    for k in range(len(c)):
        yield f'four_minus_{k}',np.delete(c,k,axis=0)
    A=np.array(list(product(range(2),range(2),range(2,4),range(2,4))))
    yield 'rectangle',A
    # All subgraphs of a 3 by 3 possible previous stimulus set
    # with a full 2 by 2 current display crossed in disjoint letters.
    for code in range(1,512):
        a=[p for i,p in enumerate(product(range(3),repeat=2))if (code>>i)&1]
        x=np.array([u+v for u in a for v in product([3,4],repeat=2)])
        yield f'product_{code}',x
def risk():
    rng=np.random.default_rng(123489)
    for tag,x in [('complete',full(4)),('five',full(5)),('cycle',cycle())]:
        H=design(x).toarray();y=target(x)
        for j in range(8):
            # Nonuniform categorical allocations, not from observed outcomes.
            p=np.exp(rng.normal(size=len(x)));p/=p.sum()
            w=fit(x,p)
            a=fit(x);u=simple(x,p)
            # Explicit arbitrary three-coordinate effects. True theta=0.7.
            expected=.7*y+H@rng.normal(size=H.shape[1])
            alpha=np.sum(w**2/p);baseline=np.sum(a**2/p)
            assert alpha<=baseline+1.e-8
            err=abs(w@expected-.7)
            assert err<1.e-8
            # Simulate exact cell-mean covariance, conditional on the allocation.
            z=rng.normal(size=(4000,len(x)))/np.sqrt(p)
            v=z@w
            yield dict(design=tag,allocation=j,weighted=alpha,equal=baseline,mc=np.mean(v*v),
                      mean_error=err,naive=u@expected-.7)
def run():
    out=ROOT/'results/S346';out.mkdir(exist_ok=True)
    tab=[]
    for q in range(2,6):
        x=full(q);r=analyze(f'q{q}',x)
        assert r['identified']==(q>=4)
        if q>=4:
            verify(x,simple(x));np.testing.assert_allclose(simple(x),fit(x),atol=1.e-10)
        tab.append(r)
    z=pd.DataFrame(tab);z.to_csv(out/'complete.csv',index=False);print(z.round(5))
    t=pd.DataFrame(analyze(name,x,check=i<3 or i==87) for i,(name,x)in enumerate(holes()))
    t.to_csv(out/'supports.csv',index=False)
    print(t.iloc[:3].to_string(index=False));print(t.groupby(['rectangle','identified']).size())
    u=pd.DataFrame(risk());u.to_csv(out/'risk.csv',index=False)
    print('max error',u.mean_error.max(),'naive median abs',u.naive.abs().median(),
          'gain median',(1-u.weighted/u.equal).median())
if __name__=='__main__':run()
