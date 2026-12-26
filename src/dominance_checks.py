"""Checks on tensor contractions, finite-support laws, counterexamples."""
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from uniform_area import order_two,lower,area
from null_variance import all_orders,target,estimate,score,coeff
from spectral_boundary import metrics
from spectral_bridge import center
ROOT=Path(__file__).resolve().parents[1]

def verify(z,L):
    n,p=z.shape;d=(n-1)*(n-2)
    t=np.array([1.,-1,0]);q=np.array([0,-1.,1])
    f,V=all_orders(z,np.broadcast_to(L,(2*n,p,p)))
    np.testing.assert_allclose(f,estimate(z,z),atol=5e-10)
    g=(d-2)/(2*d-1)
    var=q@V@q;cov=t@V@q
    w,a=order_two(z,L@L.T)
    compare=np.array([0.,a,g*var[2],g*var[3],w,0])
    got=np.r_[cov,var[1],var[0]]
    delta=np.max(np.abs(got-compare)/(1+np.abs(compare)))
    if delta>1e-8:raise ArithmeticError((n,p,compare,got))
    initial=t@V.sum(0)@t
    corrected=(t-g*q)@V.sum(0)@(t-g*q)
    assert initial-corrected>=lower(n)*sum(var)-1e-8*(1+initial)
    return dict(n=n,p=p,rank=np.linalg.matrix_rank(L),max_discrepancy=delta,
       var_q2=var[1],cov_q2=cov[1],var_q3=var[2],cov_q3=cov[2],
       var_q4=var[3],cov_q4=cov[3],weight=g,ratio=corrected/initial if initial>1e-10 else np.nan,
       decrease=initial-corrected,bound=lower(n)*sum(var))
def checks():
    r=np.random.default_rng(262646)
    for n in (4,5,6,8,11):
        for p in (2,3,5):
            for j in range(5):
                z=r.standard_normal((n,p));L=r.standard_normal((p,p))
                if j==1:z[1:]=z[1]
                if j==2:L[:,1:]=0
                if j==3:z[:,1:]=0
                if j==4:
                    z=z*np.geomspace(.03,8,p)
                    L=L*np.geomspace(1.,.05,p)
                yield dict(pattern=j,**verify(z,L))
def discrete(z,ux,uy,mode='equal'):
    n,p=z.shape
    a=np.array(list(product([-1.,1.],repeat=2*n)))
    x=z+a[:,:n,None]*ux
    y=z+a[:,n:,None]*uy
    data=estimate(x,y);truth=estimate(z,z)
    np.testing.assert_allclose(data.mean(0),truth,atol=1e-11)
    out=[]
    for h in ['area','power']:
        o=score(data,n,h,0);r=score(data,n,h)
        clean=score(truth,n,h,0)
        if h=='area':
            np.testing.assert_allclose(o,metrics(center(x),center(y))[:,3],atol=1e-10)
        assert abs(o.mean()-clean)<1e-10 and abs(r.mean()-clean)<1e-10
        out.append(dict(law=mode,target=h,atoms=len(a),expected=clean,uncorrected=o.mean(),
           corrected=r.mean(),raw_var=o.var(),new_var=r.var(),difference=r.var()-o.var()))
    return out
def counter():
    a=np.array([1.,0]);b=np.array([0.,1])
    zs=[('orthogonal_views',np.zeros((4,2)),a,b),
     ('equal_crossed',np.array([[0,0],[0,1],[4,0],[4,1.]]),a,a),
     ('equal_same',np.array([[0,0],[0,0],[4,1],[4,1.]]),a,a),
     ('equal_skewed',np.array([[0.,0.],[0.,3.],[2.,0.],[2.,3.]]),a,a)]
    return sum((discrete(z,x,y,name)for name,z,x,y in zs),[])
def run():
    d=ROOT/'results/S314';d.mkdir(exist_ok=True)
    a=pd.DataFrame(counter());print(a[['law','target','raw_var','new_var','difference']].round(7).to_string(index=False),flush=True)
    a.to_csv(d/'limits.csv',index=False)
    z=pd.DataFrame(checks());z.to_csv(d/'orders.csv',index=False)
    print('tensor tests',len(z),z.max_discrepancy.max(),z.ratio.min(),z.ratio.max(),flush=True)
    assert np.max(z.ratio)<=1.+1.e-9
if __name__=='__main__':run()

