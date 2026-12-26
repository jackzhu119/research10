"""S341. Direct counts and finite support calculations independent of score."""
from itertools import permutations,combinations,product
from math import comb
import numpy as np
import pandas as pd
from measure_source import ROOT
from slice_effect import assignments,score,single,pairs,dimension,choose

def monomials(x,k):
    a=np.array(list(combinations(range(x.shape[1]),k)),int)
    if not len(a):return np.zeros((len(x),0))
    return np.prod(x[:,a],axis=2).astype(float)
def rank(x):
    return int(np.linalg.matrix_rank(x,tol=1.e-8))if x.size else 0

def increments(n,m,L):
    x=assignments(n,m)
    if L:
        values,index,counts=np.unique(x[:,:L],axis=0,return_inverse=True,return_counts=True)
        index=index.ravel()
    else:values=np.empty((1,0));index=np.zeros(len(x),int);counts=np.array([len(x)])
    M=np.ones((len(x),1));total=1
    for k in range(1,min(m,n-m)+1):
        y=monomials(x[:,:L],k)
        c=list(pairs(n,k))
        assert len(c)==comb(n,k)-comb(n,k-1)
        u,v=np.asarray(c).transpose(1,0,2)
        z=np.prod(x[:,u]-x[:,v],axis=2).astype(float)
        pooled=np.zeros((len(counts),z.shape[1]))
        np.add.at(pooled,index,z)
        A=(pooled/counts[:,None])[index]
        d=dimension(n,m,L,k)
        r=rank(A)
        lower=np.max(abs(M.T@A))
        M=np.c_[M,y];diff=rank(M)-total
        assert d==diff==r and lower<1.e-8,(n,m,L,k,d,diff,r,lower)
        total+=d
        dual=np.nan
        if k<=n-L and k<=L:
            scoremat=np.stack([score(x,j,L)for j in combinations(range(L),k)],axis=1)
            dual=abs(scoremat.T@y/len(x)-np.eye(len(scoremat.T))).max()
            assert dual<1.e-10
        yield dict(n=n,m=m,visible=L,hidden=n-L,order=k,marks=len(x),values=len(values),
                   predicted=d,observed=diff,exchange_rank=r,lower=lower,dual=dual)
    assert total==len(counts)

def potential(x,L):
    j=np.arange(1,L+1)
    # arbitrary feedback on past events
    y=np.zeros(len(x))
    for t in range(L):
        y+=np.sin((.5+x[:,t])*j[t]+.7*y)+x[:,t]*x[:,max(0,t-1)]*.6
    return y

def law(n,m,L,k):
    x=assignments(n,m);S=list(range(L-k,L))
    y=potential(x,L)
    ref=[];loss=[];truth=0
    prob=comb(n-2*k,m-k)/comb(n,m)
    for supp in permutations(range(L,n),k):
        diff=x[:,S]-x[:,supp]
        w=np.prod(diff,axis=1)/prob
        ref.append(w);loss.append(np.mean((y*w)**2))
    w=score(x,S,L)
    np.testing.assert_allclose(w,np.mean(ref,axis=0),atol=1.e-11)
    # Counterfactual target evaluated by direct intervention on every
    # possible untouched background; do not use any design score.
    rest=assignments(n-2*k,m-k)
    for pattern in product([0,1],repeat=k):
        Y=np.zeros((len(rest),n))
        Y[:,S]=np.array(pattern);Y[:,L:L+k]=1-np.array(pattern)
        Y[:,[t for t in range(n)if t not in S and t not in range(L,L+k)]]=rest
        truth+=(-1)**(k-sum(pattern))*potential(Y,L).mean()
    est=w@y/len(y);alt=single(x,S,L)@y/len(y)
    assert max(abs(est-truth),abs(alt-truth))<1.e-10
    second=np.mean((y*w)**2)
    assert second<=np.mean(loss)+1.e-8
    confounded=y+x[:,L].astype(float)*np.prod(x[:,S[:-1]],axis=1)
    miss=w@confounded/len(y)-truth
    return dict(n=n,m=m,visible=L,k=k,assignments=len(x),anchors=len(ref),
           target=truth,estimate=est,error=abs(est-truth),second=second,
           single_second=np.mean(loss),variance_gain=np.mean(loss)-second,leakage=miss)

def run():
    out=ROOT/'results/S341';out.mkdir(exist_ok=True)
    a=pd.DataFrame(row for n in range(2,11) for m in range(1,n) for L in range(n+1)for row in increments(n,m,L))
    a.to_csv(out/'ranks.csv',index=False)
    print(len(a),'rank checks, including',len(a[(a.order>a.hidden)&(a.observed>0)]),'nonzero beyond spare count',
        a.lower.max(),a.dual.max())
    b=pd.DataFrame(law(n,m,L,k)for n in range(2,10)for m in range(1,n)
          for L in range(1,n)for k in range(1,min(3,m,n-m,L,n-L)+1))
    b.to_csv(out/'potentials.csv',index=False)
    print(len(b),'interventions, max error',b.error.max(),b.leakage.abs().median())
    print(b.query('n==9 and m==3 and k==2').round(6).to_string(index=False))
if __name__=='__main__':run()
