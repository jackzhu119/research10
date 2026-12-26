"""S360. Compare Bellman solutions with minimax programs and direct enumeration."""
from functools import lru_cache
from itertools import permutations,product
from math import comb
import numpy as np
import pandas as pd
from scipy.linalg import null_space
from scipy.optimize import minimize
from measure_source import ROOT
from quota_information import choose,info,binary,inventory_solver,binary_inventory
from cycle_entropy_checks import brute
from reserved_orders import table
def independent(v,a,D):
    k=D.shape[1]
    def fun(x):
        r=a-D@x[:k]
        return x[k]-v-r*r
    def jac(x):
        return np.c_[2*(a-D@x[:k])[:,None]*D,np.ones(len(v))]
    res=minimize(lambda x:x[k],np.r_[np.zeros(k),max(v)+max(a*a)],
        jac=lambda x:np.r_[np.zeros(k),1.],method='SLSQP',
        constraints={'type':'ineq','fun':fun,'jac':jac},options={'ftol':1.e-11,'maxiter':1000})
    if not res.success and np.min(fun(res.x))<-1.e-7:raise ArithmeticError(res.message)
    return float(res.fun)
def direct(seed):
    g=np.random.default_rng(seed)
    for k in range(2,12):
        for h in range(30):
            c=g.normal(size=k)
            if h%3==0:c[0]=0
            if h%5==0:c=np.ones(k)
            a=np.sign(c)
            v=g.normal(size=k)*(.1,1.,9.)[h%3]
            ok=g.uniform(size=k)>.08;ok[-1]=True
            d=choose(v,c,ok)
            assert np.all(d.probability[~ok]==0.)
            assert abs(v@d.probability+info(d.probability,c)-d.value)<1.e-8
            D=null_space(c[None,:])
            ref=independent(v[ok],a[ok],D[ok])
            assert abs(ref-d.value)<1.e-7
            yield dict(k=k,case=h,missing=(~ok).sum(),current=d.current,
                       optimum=d.value,reference=ref,error=abs(ref-d.value))
def law_value(paths,pi):
    """Enumerate paths and predict each step from prefix frequencies."""
    paths=np.asarray(paths)
    u=np.asarray(pi)
    assert abs(u.sum()-1.)<1.e-9
    k=paths.max()+1
    total=0.
    for i in range(paths.shape[1]):
        mask={}
        for h,p in zip(paths,u):
            t=tuple(h[:i])
            if t not in mask:mask[t]=np.zeros(k)
            mask[t][h[i]]+=p
        total+=sum(a.sum()*info(a/a.sum())for a in mask.values()if a.sum()>0)
    return total
def inventories():
    U=inventory_solver()
    for counts in [(1,1),(3,1),(3,3),(5,2),(6,3),(2,2,2),(2,3,1),(2,1,1,1),
                (6,6),(16,16),(48,48),(100,100),(8,8,8),(10,10,10,10),(1,)*5,(1,)*200]:
        k=len(counts);n=sum(counts);r=U(counts)
        check=np.nan
        if n<=9:
            paths=sorted(set(permutations(np.repeat(np.arange(k),counts))))
            prob=[]
            for path in paths:
                x=list(counts);p=1.
                for i in path:
                    if min(x)>0:u=U(tuple(x))['probability'][i]
                    else:u=x[i]/sum(x)
                    p*=u;x[i]-=1
                prob.append(p)
            check=max(abs(law_value(paths,prob)-r['optimum']),
                abs(law_value(paths,np.ones(len(paths))/len(paths))-r['uniform']))
            assert check<1.e-8
        assert r['optimum']+1.e-8>=r['uniform']
        yield dict(labels=k,n=n,counts='-'.join(map(str,counts))if k<12 else '200 singular',
            optimum=r['optimum'],uniform=r['uniform'],gain=r['optimum']-r['uniform'],
            first_p=r['probability'][0],first_uniform=counts[0]/n,immediate=r['immediate'],error=check)
def transition_graph(r):
    # Daughter path counts give exactly the uniform viable and reserved
    # laws. This recursion is independent of the arborescence formulas.
    def mix(l,h,n,m):
        p=n/(n+m)
        return p*l+(1-p)*h+4*p*(1-p)
    @lru_cache(None)
    def visit(u,c):
        if not any(c):
            assert u==2
            return 1,0.,0.,0.,1,0.
        a=[]
        for bit in range(2):
            j=u*2+bit
            if not c[j]:continue
            q=c[:j]+bytes([c[j]-1])+c[j+1:]
            n,opt,uni,coin,m,res=visit(2*bit+1-u%2,q)
            if not n:continue
            if bit==0 and c[j]==1 and c[j+1]==0:m=0
            a.append((n,opt,uni,coin,m,res))
        if not a:return 0,0.,0.,0.,0,0.
        if len(a)==1:return a[0]
        (n,opt,uni,coin,m,res),(N,O,U,C,M,R)=a
        out=n+N,binary(opt,O)[0],mix(uni,U,n,N),mix(coin,C,1,1),m+M,mix(res,R,m,M)if m+M else 0.
        return out
    n,opt,uni,coin,m,res=visit(2,bytes([r]*8))
    states=visit.cache_info().currsize;visit.cache_clear()
    assert n==8*m and m==comb(2*r-1,r)**4
    if r==1:closed=0.
    else:
        k=2*r-1
        h=sum(1/i for i in range(1,k+1))
        closed=16*r*(r-1)*(k-h)/(k*(k-1))
    assert abs(res-closed)<1.e-8
    assert opt>=max(uni,coin,res)-1.e-7
    if r<=2:
        paths=[np.array(x[1:])//2 for x in brute(table(r),2)]
        assert abs(law_value(paths,np.ones(n)/n)-uni)<1.e-9
    return dict(quota=r,steps=8*r,states=states,log2_paths=np.log2(float(n)),
            optimum=opt,uniform_tour=uni,uniform_viable_next=coin,reserved=res,
            gap_to_uniform=opt-uni,gap_to_reserved=opt-res)
def run():
    out=ROOT/'results/S360';out.mkdir(exist_ok=True)
    a=pd.DataFrame(direct(360))
    print(len(a),'max value error',a.error.max(),flush=True)
    a.to_csv(out/'decisions.csv',index=False)
    t=pd.DataFrame(inventories())
    t.to_csv(out/'inventories.csv',index=False);print(t.round(6).to_string(index=False),flush=True)
    z=pd.DataFrame(transition_graph(k)for k in [1,2,3,5,8,10,12])
    z.to_csv(out/'tours.csv',index=False);print(z.round(6).to_string(index=False))
if __name__=='__main__':run()
