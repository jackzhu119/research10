"""S209. Finite verification and an independent full-simplex numerical solver."""
import sys
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from terminal_projection import project,channels,sketch,information
from coarse_time import frontier

def normalize(v):return v/v.sum(axis=1,keepdims=True)

def independent(d):
    """Optimize the distribution of all physical outputs at once. No partitions in the solver."""
    k=len(d.prior)
    B=[];u=[]
    for i in range(k):
        for h,r in np.ndindex(d.observed.shape[1:]):
            if d.observed[i,h,r]==0:continue
            z=(d.mask==h)&((np.arange(k+1)==i+1)==bool(r))
            B.append(z.astype(float));u.append(d.observed[i,h,r]*d.prior[i])
    u=np.asarray(u);B=np.asarray(B)
    loss=lambda q:-u@np.log(B@q)
    grad=lambda q:-(u/(B@q))@B
    q0=np.full(k+1,1/(k+1))
    r=minimize(loss,q0,jac=grad,bounds=[(1.e-13,1.)]*(k+1),
         constraints={'type':'eq','fun':lambda q:q.sum()-1,'jac':lambda q:np.ones(k+1)},
         method='SLSQP',options={'ftol':1.e-13,'maxiter':1000})
    if not r.success:raise ArithmeticError(r.message)
    def theta(v):
        q=softmax(v)
        return loss(q),q*(grad(q)+1.)
    # An independent parameterization on the full simplex, including the
    # row where SLSQP claimed convergence despite a nonzero feasible descent.
    z=minimize(theta,np.zeros(k+1),jac=True,method='BFGS',options={'gtol':1.e-12,'maxiter':5000})
    def gap(q):return max(0.,float(grad(q)@q-grad(q).min()))
    return dict(slsqp_error=abs((loss(r.x)-loss(d.marginal))/np.log(2)),
        bfgs_error=abs((loss(softmax(z.x))-loss(d.marginal))/np.log(2)),
        slsqp_status=int(r.status),bfgs_status=int(z.status),slsqp_gap=gap(r.x),
        bfgs_gap=gap(softmax(z.x)),certificate_gap=gap(d.marginal))

def extreme(W,p):
    k=len(W);v=normalize(W)
    weights=channels(k)
    if k>2:weights['pair']=np.r_[0,1+np.arange(k)//2]
    xs=[project(*sketch(W,weights[name]),weights[name],p) for name in (['target','flag','pair','full'] if k>2 else ['target','flag','full'])]
    assert min(np.diff([u.bits for u in xs]))>=-1.e-10
    np.testing.assert_allclose(xs[-1].channel,v,atol=1.e-12)
    if k==2:
        np.testing.assert_allclose(xs[1].channel,v,atol=1.e-12)
        if np.isclose(p[0],.5):
            def times(row,n):return np.where(np.arange(sum(row))<row[n],1,np.inf)
            ref=frontier(times(W[0],1),times(W[1],2),2)
            np.testing.assert_allclose(ref.info(),xs[0].bits,atol=1.e-12)
    return [u.bits for u in xs]

def exhaust(k,n):
    rows=[r for r in product(range(n+1),repeat=k+1) if sum(r)==n]
    out=[]
    for v in product(rows,repeat=k):out.append(extreme(np.array(v),np.full(k,1/k)))
    a=np.asarray(out)
    return dict(k=k,n=n,tables=len(a),zero_target=int((abs(a[:,0])<1.e-11).sum()),
          above_target=int((a[:,1]-a[:,0]>1.e-11).sum()),max_flag_gap=(a[:,-1]-a[:,1]).max())

def varied(reps=300):
    r=np.random.default_rng(209);rows=[]
    for i in range(reps):
        k=int(r.integers(2,11));p=r.dirichlet(np.ones(k))
        W=r.integers(0,30,(k,k+1));W[W.sum(1)==0,0]+=1
        mask=np.unique(r.integers(0,k+1,k+1),return_inverse=True)[1]
        sequence=extreme(W,p)
        sol=project(*sketch(W,mask),mask,p)
        errors=independent(sol);assert errors["bfgs_error"]<1.e-8 and errors["certificate_gap"]<1.e-8
        u=r.permutation(k);permutation=np.r_[0,1+u]
        z=W[u][:,permutation];m=r.permutation(mask.max()+1)[mask[permutation]]
        check=project(*sketch(z,m),m,p[u])
        assert abs(check.bits-sol.bits)<1.e-10
        rows.append(dict(draw=i,k=k,groups=mask.max()+1,reference=sequence[-1],minimum=sol.bits,**errors))
    return rows

def run(dest):
    dest.mkdir(exist_ok=True,parents=True)
    e=pd.DataFrame([exhaust(2,6),exhaust(3,2),exhaust(4,1)])
    b=pd.DataFrame(varied())
    e.to_csv(dest/'exact_masks.csv',index=False);b.to_csv(dest/'weighted.csv',index=False)
    print(e.to_string(index=False));print(b[['slsqp_error','bfgs_error','slsqp_gap','bfgs_gap','certificate_gap']].max());print(b[b.slsqp_error>1.e-8].to_string(index=False))
if __name__=='__main__':run(Path(sys.argv[1]))
