from pathlib import Path
from itertools import product,combinations
from fractions import Fraction as F
import numpy as np
import pandas as pd
from response_area import exterior,area,label_area,rank_prediction
from gain_orientation import residual,coefficient,fifth
out=Path(__file__).resolve().parents[1]/'results/S305'
def exhaustive():
    rows=[]
    for k,t,amp in [(3,3,4),(4,3,4),(7,3,4),(3,4,3),(4,4,3),(3,5,2),(5,5,2)]:
        code=np.array(list(product(range(k*amp),repeat=t)))
        y=code//amp;a=code%amp+1
        x=np.eye(k)[y]*a[:,:,None]
        z=residual(x);v=area(z);f=fifth(z)
        r=np.linalg.matrix_rank(z,tol=1.e-9)
        pred=np.array([rank_prediction(u,b,k)for u,b in zip(y,a)])
        assert (r==pred).all() and np.array_equal(v>1.e-9,r>=2)
        lo=f-2*a.min(1)*v;hi=3*a.max(1)*v-f
        assert min(lo.min(),hi.min())>-1.e-10
        same=a.min(1)==a.max(1)
        assert np.max(abs(lo[same]))<1.e-10
        rows.append(dict(T=t,K=k,gains=amp,panels=len(y),active=int((r>=2).sum()),
            min_slack=min(lo.min(),hi.min()),constant_error=max(abs(lo[same])),rank_error=int(np.sum(r!=pred))))
    pd.DataFrame(rows).to_csv(out/'support.csv',index=False)
    print(pd.DataFrame(rows).round(6).to_string(index=False))
def exact():
    states=[]
    for k in [3,4,5,9,36]:
        count=0
        for y,gains in product(product(range(3),repeat=3),product(range(1,7),repeat=3)):
            # Independent integer Gram matrix of the two differences.
            v=np.eye(k,dtype=int)[list(y)]*np.array(gains)[:,None]
            w=v[:2]-v[2]
            M=k*(w@w.T)-np.outer(w.sum(1),w.sum(1))
            d=F(int(M[0,0]*M[1,1]-M[0,1]**2),k*k)
            assert F(label_area(y,tuple(map(F,gains)),k))==d
            u=F(round(coefficient(k,y,gains)),k)
            a,b,c=gains
            q=a*b*c*(a*b+a*c+b*c)if len(set(y))==3 else 0
            assert u==d*sum(gains)-q and 2*min(gains)*d<=u<=3*max(gains)*d
            count+=1
        states.append(dict(K=k,triples=count,failures=0))
    pd.DataFrame(states).to_csv(out/'triangles.csv',index=False)
def discrete():
    rng=np.random.default_rng(110305)
    rows=[]
    for t,k in [(3,4),(4,5),(5,6),(6,6)]:
        z=rng.normal(size=(t,k))
        x=rng.normal(size=(2,t,k))
        modes=np.array(list(product((-1.,2.),repeat=2*t))).reshape(-1,2,t,1)
        p=np.prod(np.where(modes>0,1/3,2/3),axis=(1,2,3))
        shifts=2*rng.normal(size=(2,1,k))+rng.normal(size=(2,t,1))
        a=residual(z+x*modes+shifts);b=residual(z)
        h=min(t,k)-1
        ref=exterior(b,d=h)
        est=exterior(a[:,0],a[:,1],h)
        # Reference also via SVD of the clean panel.
        lam=np.linalg.svd(b,compute_uv=False)**2/t
        truth=np.poly(-lam)[:h+1]
        np.testing.assert_allclose(truth,ref,atol=1.e-10)
        np.testing.assert_allclose(est[:,2],area(a[:,0],a[:,1]),atol=1.e-11)
        for j in range(1,h+1):
            u=p@est[:,j]
            rows.append(dict(T=t,K=k,order=j,atoms=len(p),target=truth[j],mean=u,error=abs(u-truth[j]),
               negative=p@(est[:,j]<0),sd=np.sqrt(p@(est[:,j]-u)**2)))
    q=pd.DataFrame(rows)
    assert q.error.max()<1.e-9
    q.to_csv(out/'exterior.csv',index=False)
    print(q.round(6).to_string(index=False))
if __name__=='__main__':
    out.mkdir(exist_ok=True)
    exact();exhaustive();discrete()
