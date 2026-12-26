"""S364. Finite exact-count expectations for baseline order laws.

Use the one-parameter stationary chain at its population (not finite
sample) setting rho, replacing p by the composition still required.
Force completion on exhaustion. For fixed 0<=rho<1 its asymptotic
pair-information rate equals first_order(rho,p,2,W): to see this,
let P_t be inventory fractions just before emission X_t (one-hot),
m_t=n+1-t. Start with X_0=p, stop on the first boundary. Before stopping
 E[X_t | past] = (1-rho) P_t + rho X_(t-1).
Write D_t for the bounded martingale difference of X_t. Exactly,
 (1-rho)(X_t-P_t) = D_t - rho (X_t-X_(t-1)).
Divide by m_t-1 and sum, giving the change in inventory proportions
times -(1-rho). Before any fixed fractional cutoff m_t >= eps*n the
stopped martingale sum has expected squared maximum O(1/n) by Doob,
and summation by parts bounds the second sum by O(1/n) pathwise.
Thus P_t stays close to p uniformly in probability until the cutoff,
and early boundary hits vanish. Averaging the displayed identity over
times up to that cutoff forces the mean empirical previous label
frequencies to approach p. The conditional pair law there is uniformly
close in probability to the stationary chain kernel applied to X_(t-1)
(two interior updates change P by o(1)). Bounded convergence and then
eps -> 0 prove the claim. The rule is feasible, not an optimality claim.
For exact comparisons, also score uniform complete shuffles and the
one-step optimizer of S360, including all impossible starts as zero.
"""
import numpy as np
import pandas as pd
from itertools import combinations
from measure_source import ROOT
from overlap_capacity import markov,reward,tensor
from assignment_cones import masses

def law(n,k,rho=0.):
    # probability of selecting label 1, previous label -1/0/1
    a=np.arange(n+1,dtype=float)/n
    q=np.array([a,(1-rho)*a,(1-rho)*a+rho])
    q[:,0]=0.;q[:,-1]=1.
    return q
def path_set(n,k):
    x=list(combinations(range(n),k))
    a=np.zeros((len(x),n),int)
    a[np.arange(len(x))[:,None],np.asarray(x,dtype=int)]=1
    return a
def enumerate_value(n,k,rho,W):
    a=path_set(n,k);p=np.ones(len(a));y=np.zeros(len(a),int);x=np.full(len(a),k)
    for i in range(n):
        u=law(n-i,None,rho)[y,x]
        p*=np.where(a[:,i],u,1.-u)
        y=a[:,i]+1;x-=a[:,i]
    assert np.all(x==0)and abs(p.sum()-1)<1.e-10
    return reward((masses(a,2,2)@p).reshape(-1,4),W).sum()
def table(n,rho=0.,q=.5,one=False):
    # columns: pair, single, predictable count, full-menu count
    W=tensor([1.-q,q],2)
    v=np.zeros((3,1,4));u=np.zeros((3,1))
    for m in range(1,n+1):
        x=law(m,None,rho)
        if one:
            x[:,1:-1]=np.clip(.5+(v[0,:-1,1]-v[0,1:,1])/8.,0.,1.)
        a=x[:,1:-1]
        P=np.stack([(1-a)*(1.-u[1,1:]),(1-a)*u[1,1:],
                      a*(1.-u[2,:-1]),a*u[2,:-1]],axis=-1)
        step=np.stack([reward(P,W),4*a*(1.-a),np.maximum(a,1.-a),np.all(P>0,axis=-1)],axis=-1)
        r=step+(1-a[:,:,None])*v[1,1:,:]+a[:,:,None]*v[2,:-1,:]
        v=np.pad(r,((0,0),(1,1),(0,0)))
        v[:,0,2]=v[:,-1,2]=m
        u=x
        yield m,v[0]
def run():
    out=ROOT/'results/S364';out.mkdir(exist_ok=True)
    data=[]
    for den in [2,3,4,10]:
        p=1/den
        for q in sorted({p,.5}):
            r=markov([1-p,p],2,[1-q,q]);rho=r['rho']
            for name,d,one in [('shuffle',0.,False),('bridge',rho,False),('single',0.,True)]:
                if name=='bridge'and d==0:continue
                for n,v in table(1800,d,q,one):
                    if n%den or n not in (6,8,9,10,12,18,24,30,36,40,48,60,72,80,90,96,120,180,240,360,480,600,720,900,1200,1800):continue
                    k=n//den;z=v[k]
                    if n<=12 and not one:
                        f=enumerate_value(n,k,d,tensor([1-q,q],2))
                        assert abs(f-z[0])<1.e-8
                    data.append(dict(n=n,rare=k,p=p,q=q,method=name,rho=d,iid_rate=r['iid'],
                          chain_rate=r['chain'],pair=z[0],single=z[1],guess=z[2]/n,coverage=z[3]/(n-1),
                          rate=z[0]/(n-1),matched_remainder=n-1-2*np.log(n)-z[0]if q==p else np.nan))
    a=pd.DataFrame(data)
    a.to_csv(out/'finite.csv',index=False)
    b=a[a.q==.5].pivot(index=['p','n'],columns='method',values='pair')
    print(b.reset_index().query('n in [9, 30, 90, 1800]').round(5).to_string(index=False))
    print(a.loc[(a.n==9)&(a.q==.5),['method','rho','pair','single','guess','coverage']].round(6).to_string(index=False))
if __name__=='__main__':run()
