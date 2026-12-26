"""Exact rational and independent sign-feasibility checks for S296."""
from pathlib import Path
from itertools import combinations_with_replacement,product,permutations
from collections import Counter
import numpy as np
import pandas as pd
import sympy as sp
from gain_orientation import coefficient,triple
out=Path(__file__).resolve().parents[1]/'results/S296'
def contractions():
    W=3*np.eye(3,dtype=int)-np.ones((3,3),dtype=int)
    q=Counter();n=Counter()
    for ix in product(range(3),repeat=5):
        m=W[:,ix]
        counts=Counter(ix)
        if len(counts)==1:key='fifth'
        elif 1 in counts.values():key='singleton'
        else:
            common=next(i for i,s in counts.items()if s==2)
            key={0:'diag_times_sum',1:'mixed_pair',2:'trace_product'}[ix[:2].count(common)]
        q[key]+=int(5*m[:,:2].prod(1).sum()*m[:,2:].prod(1).sum()-6*m.prod(1).sum())
        n[key]+=1
    assert len(q)==5 and [q[s]for s in ['fifth','trace_product','mixed_pair','diag_times_sum']]==[0,972,972,-1944]
    pd.DataFrame([dict(term=k,multiplicity=n[k],coefficient=q[k],vanishes_by_centering=k=='singleton')for k in q]).to_csv(out/'contraction.csv',index=False)
def symbolic():
    a,b,c,k=sp.symbols('a b c K',positive=True)
    rows=[];g=(a,b,c)
    expected=[0,(k-2)*c**2*(a-b)**2*(a+b+c),
             (k-2)*sum(s**3*t**2 for s,t in permutations(g,2))+2*a*b*c*(a**2+b**2+c**2+a*b+b*c+a*c)]
    for idx,labels in enumerate([[0,0,0],[0,0,1],[0,1,2]]):
        # Three named columns and one representative of K-3 absent columns.
        A=sp.Matrix([[x*(int(i==j)-1/k)for j in range(4)]for x,i in zip(g,labels)])
        R=(3*sp.eye(3)-sp.ones(3))*A
        def value(i,d):
            return sp.cancel(sum(R[i,j]**d for j in range(3))+(k-3)*R[i,3]**d)
        u=[value(i,3)for i in range(3)];v=[value(i,2)for i in range(3)]
        P=sp.cancel(k*(5*sum(u)*sum(v)-6*sum(s*t for s,t in zip(u,v)))/162)
        e=sp.cancel(P-expected[idx])
        assert e==0
        rows.append(dict(labels=idx+1,identity_error=str(e),balanced_reduction=str(sp.factor(P.subs({b:a,c:a})))))
    pd.DataFrame(rows).to_csv(out/'symbolic.csv',index=False)
def alias_constraints(x):
    """Independent feasibility. Enumerate every alternative label string.

    Given an integer input panel x and proposed opposite choice j_t,
    let b be alternative additive column offsets. All unselected
    alternatives l have b_l-b_i = x_tl-x_ti for one unselected
    reference i. The selected column has strict > instead. Combine
    constraints by longest paths. Add one to strict edges after
    multiplying every integer weight by K+1. This preserves feasibility:
    a simple cycle has <=K edges. A strict cycle with zero total
    weight, or a positive cycle, is infeasible, while a negative
    integral cycle remains negative under the integer perturbation.
    """
    t,k=x.shape
    a=alternatives(t,k)
    p=np.full((len(a),k,k),-10**6,dtype=np.int64)
    z=np.arange(len(a));indices=np.arange(k)
    for i in range(t):
        h=(a[:,i]+1)%k
        q=(x[i]-x[i,h,None])*(k+1)
        winner=indices==a[:,i,None]
        p[z,h]=np.maximum(p[z,h],q+winner)
        p[z,:,h]=np.maximum(p[z,:,h],np.where(winner,-10**6,-q))
    for j in range(k):np.maximum(p,p[:,:,j,None]+p[:,None,j,:],out=p)
    return int((p.diagonal(axis1=-2,axis2=-1).max(1)<=0).sum())
from functools import lru_cache
@lru_cache(None)
def alternatives(t,k):return np.array(list(product(range(k),repeat=t)))
def oracle():
    stats=[]
    for k in (2,3,4):
        for n in (3,4,5):
            count=zero=amb=mistake=below=above=cases=0
            labels=list(product(range(k),[1,2,4]))
            for rows in combinations_with_replacement(labels,n):
                # Include all multisets of labelled gains, up to trial permutations.
                y,a=np.array(rows).T
                X=np.eye(k,dtype=np.int64)[y]*a[:,None]
                W=X*n*k-X.sum(0)*k-X.sum(1,keepdims=True)*n+X.sum()
                H=W.T@W;D=(W*W).T@W
                N=int(H.trace()*D.trace()+(H*D).sum()-2*(H.diagonal()@D.sum(0)))
                mixed=sum(int(coefficient(k,y[list(ix)],a[list(ix)])) for ix in __import__('itertools').combinations(range(n),3))if k>2 else 0
                if N!=(n*k)**4*mixed:raise AssertionError((rows,N,mixed))
                alias=k==2 or len(set(y))<2 or len(set(rows))<=2
                alt=alias_constraints(X)
                if alias!=(alt>0) or (N==0)!=alias or N<0:mistake+=1
                count+=1;zero+=int(N==0);amb+=alt>0;cases+=k**n
                below+=int((W**3).sum()<0 and not alias)
                above+=int((W**3).sum()>0 and not alias)
            stats.append(dict(K=k,T=n,panels=count,opposites=cases,aliases=amb,fifth_zero=zero,mismatch=mistake,
               identifiable_cubic_negative=below,identifiable_cubic_positive=above))
            assert mistake==0
    d=pd.DataFrame(stats)
    print(d.to_string(index=False),flush=True)
    print(d.iloc[:,2:].sum().to_dict())
    d.to_csv(out/'assignments.csv',index=False)
if __name__=='__main__':contractions();symbolic();oracle()
