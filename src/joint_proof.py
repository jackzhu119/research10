"""S180. Independent sums over all legal quota orders and all measured symbols."""
from pathlib import Path
from itertools import permutations,product
from math import factorial
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
import pandas as pd
from joint_risk import predict,filtration,measure,curvature,solve

def cases():
    return [(1,1,1),(1,1,1,1),(2,1,1),(2,2),(2,2,1)]

def covariance(q):
    return np.diag(q)-np.outer(q,q)

def explicit(n):
    key='-'.join(map(str,n));K=len(n);N=sum(n);pi=np.array(n)/N
    paths=np.array(sorted(set(permutations(np.repeat(np.arange(K),n)))))
    assert len(paths)*np.prod([factorial(z) for z in n])==factorial(N)
    evidence=np.array(list(product(range(K),repeat=N)))
    model=np.eye(K)*.5+.5/K
    inputs=np.log(model[evidence]);forecasts,risk,iterations=predict(inputs,n,detail=True)
    y=np.eye(K,dtype=int)[paths]
    likelihood=np.exp(np.einsum('bik,pik->bpi',inputs,y))
    weights=likelihood.cumprod(2)
    discrepancies=[];cov_error=0.;optimizer_error=0.
    for j,(p,w,a) in enumerate(filtration(inputs,n)):
        q=weights[:,:,j]
        q=q/q.sum(1,keepdims=True)
        np.testing.assert_allclose(q@y[:,j],np.exp(forecasts['quota'][:,j]),atol=1e-12)
        remaining=(np.asarray(n)-y[:,:j].sum(1))/(N-j)
        cov_error=max(cov_error,np.max(abs(np.mean([covariance(u) for u in remaining],0)-curvature(N,N-j)*covariance(pi))))
        for k,row in enumerate(a):
            allowed=np.all(abs(remaining-row*pi)<1e-12,axis=1)
            assert allowed.any()
            discrepancies.append(np.max(abs(q[:,allowed].sum(1)-w[:,k])))
        # Solve directly by log-coordinate optimization without scaling.
        for i in [0,len(evidence)//3,len(evidence)-1]:
            goal=q[i]@y[:,j]
            def fg(t):
                z=np.r_[t,0.];d=np.exp(z-logsumexp(z))
                mass=a@d
                obj=logsumexp(z)*2+w[i]@np.log(mass)-2*goal@z
                grad=d+(w[i]/mass@a)*d-2*goal
                return obj,grad[:-1]
            result=minimize(fg,np.zeros(K-1),jac=True,method='BFGS',tol=1e-11)
            if max(abs(result.jac))>1.e-7:raise ArithmeticError('First order discrepancy')
            z=np.r_[result.x,0.]
            optimizer_error=max(optimizer_error,np.max(abs(np.exp(z-logsumexp(z))-np.exp(forecasts['joint'][i,j]))))
    assert optimizer_error<1e-7 and max(discrepancies)<1e-11 and cov_error<1e-12
    checks=dict(quota=key,orders=len(paths),symbols=len(evidence),max_iterations=max(iterations),
        posterior=max(discrepancies),curvature=cov_error,bfgs=optimizer_error)
    scores=[]
    for law in ['independent','shared']:
        vals={k:np.zeros(3) for k in risk};direct={k:np.zeros(3) for k in risk}
        for j,path in enumerate(paths):
            prob=weights[:,j,-1] if law=='independent' else (
                 .5*(evidence==path).all(1)+.5/K*(evidence==evidence[:,:1]).all(1))
            assert abs(prob.sum()-1)<1.e-12
            v=np.tile(path,len(evidence))
            s={m:measure(v,forecast.reshape(-1,K),n) for m,forecast in forecasts.items()}
            for k in risk:
                for idx,col in enumerate(['total','choice','joint']):
                    change=(s[k][col]-s['unary'][col]).reshape(-1,N).mean(1)
                    vals[k][idx]+=prob@change/len(paths)
                direct[k]+=prob@risk[k].mean(1)/len(paths)
        for k,(gain,choice,joint) in vals.items():
            if law=='independent':
                np.testing.assert_allclose(direct[k],[gain,-choice,2*joint],atol=1.e-12)
                assert vals['joint'][2]+1e-12>=joint
            scores.append(dict(quota=key,law=law,method=k,gain=gain,choice=choice,joint=joint))
    return checks,scores

def weak(n):
    x=np.random.default_rng(180).normal(size=(10,sum(n),len(n)))
    rows=[]
    for eps in [.04,.02,.01,.005]:
        a=predict(x*eps,n)
        err=np.max(abs(a['joint']-a['curvature']))
        rows.append(dict(quota='-'.join(map(str,n)),epsilon=eps,error=err,scaled=err/eps**2))
    return rows

def run(dest):
    dest.mkdir(exist_ok=True,parents=True)
    terms,scores=zip(*(explicit(q) for q in cases()),strict=True)
    t=pd.DataFrame(terms);v=pd.DataFrame(sum(scores,[]))
    t.to_csv(dest/'checks.csv',index=False);v.to_csv(dest/'scores.csv',index=False)
    pd.DataFrame([z for n in cases() for z in weak(n)]).to_csv(dest/'local.csv',index=False)
    print(t.to_string(index=False))
    print(v.pivot(index=['quota','law'],columns='method',values='joint').round(8).to_string())

if __name__=='__main__':run(Path(sys.argv[1]))
