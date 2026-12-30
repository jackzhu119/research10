"""Independent verification of S731 on complete finite statistical experiments.

Variables of each LP are unrestricted probabilities on *entire schedules*.
Constrain item marginals in every position for every configuration outside
the tested fold. No permutation symmetries or independence in the LP.
"""
import itertools as it
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix,vstack
from first_order import tab
from fold_counterbalance import forecast


def objectives(x,k):
    # x: enumeration, person, position
    n,L=x.shape[1:]
    a=np.stack([(x==j).sum(1)for j in range(k)],axis=2)
    b=a.mean(1,keepdims=True)
    xlog=lambda x:x*np.log2(np.maximum(x,1.e-40))
    v=((a-b)**2).sum(2).mean(1)
    info=(xlog(a)-xlog(b)).sum(2).mean(1)/n
    return v,info


def solve(x,f,k):
    n,L=x.shape[1:];m=len(x)
    rows=[csr_matrix(np.ones((1,m)))]
    for g in set(f):
        c=np.flatnonzero(f==g)
        _,s=np.unique(x[:,f!=g,:].reshape(m,-1),axis=0,return_inverse=True)
        s=s.ravel();q=np.arange(m)
        for i in c:
            for j in np.unique(x[0,i])[:-1]:
                d=int((x[0,i]==j).sum())
                for t in range(L-1):
                    coef=L*(x[:,i,t]==j).astype(int)-d
                    rows.append(csr_matrix((coef,(s,q)),shape=(int(s.max())+1,m)))
    a=vstack(rows,format='csr')
    rhs=np.zeros(a.shape[0]);rhs[0]=1
    # Last label follows from total 1; last slot from each exact inventory.
    residual=0.;loss=[]
    for obj in objectives(x,k):
        if m==1:
            loss.append(float(obj[0]));continue
        v=linprog(obj,A_eq=a,b_eq=rhs,bounds=(0,None),method='highs')
        assert v.success
        residual=max(residual,np.max(np.abs(a@v.x-rhs)),max(0.,-v.x.min()))
        loss.append(v.fun)
    return loss,residual,a.shape[0]


def lp(n,L,k,fold):
    f=np.array(fold);max_v=max_info=max_resid=0.
    count=0;rows=0;assignments=0;lp=0
    # Exhaust all inventories up to permutations inside each fold.
    menus=list(it.combinations_with_replacement(range(k),L))
    groups=[list(it.combinations_with_replacement(menus,int((f==c).sum())))for c in sorted(set(f))]
    for picks in it.product(*groups):
        a=np.empty((n,L),dtype=int)
        for j,t in enumerate(picks):a[f==j]=t
        x=np.array(list(it.product(*[sorted(set(it.permutations(r)))for r in a])),int)
        pred=forecast(a,f)
        (v,info),err,d=solve(x,f,k)
        max_v=max(max_v,abs(v-pred['protected_v']))
        max_info=max(max_info,abs(info-pred['protected_bits']))
        max_resid=max(max_resid,err)
        count+=1;rows+=d;assignments+=len(x);lp+=2*int(len(x)>1)
    assert max(max_resid,max_v,max_info)<1.e-9
    return dict(people=n,slots=L,items=k,assignment='g'+''.join(map(str,fold)),inventories=count,
                variables=assignments,constraints=rows,linear_programs=lp,
                v_error=max_v,bits_error=max_info,feasibility_error=max_resid)


def exhaustive(n,L,k,fold):
    """Integer numerator verification on every globally balanced table.
    Squared dispersions V,Z,A are scaled by L^2. Avoid floating-point
    comparisons entirely. The numerator of 2a(Z-V)-a^2 A-a(H-G)
    has nonnegative sign iff the analytic bound is attained or beaten.
    """
    f=np.array(fold)
    m=max(np.bincount(f));F=len(set(f))
    count=zero=sharp=positive=total=0
    for first in range(0,k**(n*L),8000):
        t=np.arange(first,min(first+8000,k**(n*L)),dtype=np.int64)
        x=np.zeros((len(t),n*L),int)
        for i in range(n*L):t,x[:,i]=np.divmod(t,k)
        z=np.eye(k,dtype=np.int64)[x].reshape(len(x),n,L,k)
        total+=len(z)
        u=z.sum(1);valid=np.ptp(u,axis=1).max(1)<=1
        if not valid.any():continue
        z=z[valid];u=u[valid];count+=len(z)
        def spread(a):
            s=a.sum(1,keepdims=True)
            return (L*(a*a).sum((1,2))-(s*s).sum((1,2)))
        def least(a):
            r=a.sum(1)%L
            return (r*(L-r)).sum(1)
        G=least(u)
        assert (G==spread(u)).all()
        H=np.zeros_like(G);Z=H.copy();A=H.copy();cross=H.copy()
        for j in range(F):
            h=z[:,f==j].sum(1);b=u-h
            H+=least(h);Z+=spread(h);A+=int((f==j).sum())*spread(b)
            cross+=(L*(h*b).sum((1,2))-(h.sum(1)*b.sum(1)).sum(1))
        assert (cross==G-Z).all()
        a=H-G;b=m*((F-2)*G+H)
        assert (a>=0).all()and (a<=b).all()
        d=2*a*b*(Z-G)-a*a*A-a*a*b
        assert (d>=0).all()
        zero+=int((a==0).sum());sharp+=int(((d==0)&(a>0)).sum());positive+=int((a>0).sum())
    assert positive+zero==count
    if F==n:assert sharp==positive
    return dict(people=n,slots=L,items=k,assignment='g'+''.join(map(str,fold)),tables=total,
             globally_balanced=count,strict_guarantee=positive,positive_exact_before_projection=sharp,zero_floor=zero,
             violations=0)


if __name__=='__main__':
    a=[];b=[]
    for n,L,k,f in [(3,3,2,[0,0,1]),(3,3,2,[0,1,2]),(3,3,3,[0,0,1]),
                     (3,3,3,[0,1,2]),(4,2,3,[0,0,1,1]),(4,2,3,[0,1,2,3])]:
        r=lp(n,L,k,f);print(r,flush=True);a.append(r)
    for n,L,k in [(3,3,2),(3,3,3),(4,3,3),(5,2,3),(4,4,2)]:
        for F in sorted({2,3,n}):
            f=[j%F for j in range(n)]
            b.append(exhaustive(n,L,k,f))
    tab(731,'linear_programs',a)
    tab(731,'integer',b)
    print(pd.DataFrame(b)[['tables','globally_balanced','strict_guarantee','violations']].sum().to_dict())
