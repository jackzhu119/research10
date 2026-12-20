"""Recover physical affine gains and offsets from one unsigned speed per tick."""
import numpy as np
from scipy.optimize import least_squares
from itertools import product

def normalized(x,y):
    x=np.asarray(x,float);y=np.asarray(y,float)
    if x.shape!=(5,2) or y.shape!=(5,) or not (y>=0).all():
        raise ValueError('Need five 2D inputs and five nonnegative scalar speeds')
    if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Nonfinite input')
    mu=x.mean(0);sd=x.std(0);sd[sd==0]=1.
    scale=np.sqrt(np.mean(y**2))
    if not scale:scale=1.
    return (x-mu)/sd,y/scale,mu,sd,scale

def lift(z,r):
    a,b=z.T
    m=np.column_stack([a*a,2*a,b*b,2*b,np.ones(len(z))])
    coef,_,rank,s=np.linalg.lstsq(m,r*r,rcond=None)
    physical=coef[0]>0 and coef[2]>0
    params=None
    if physical:
        g=np.sqrt(coef[[0,2]])
        params=np.r_[g,coef[[1,3]]/g]
    return coef,params,rank,s

def starts(c,exact):
    if exact is not None:yield exact
    p=np.empty(4)
    for j in [0,1]:
        d,h=c[j*2:j*2+2]
        w,v=np.linalg.eigh([[d,h],[h,c[4]/2]])
        p[[j,j+2]]=np.sqrt(max(0,w[-1]))*v[:,-1]
    yield p
    for a,b in product((-1.,1.),repeat=2):yield np.array([.5,.5,.5*a,.5*b])

def evaluate(z,p):
    v=z*p[:2]+p[2:]
    speed=np.sqrt(np.sum(v*v,axis=1))
    u=np.divide(v,speed[:,None],out=np.zeros_like(v),where=(speed[:,None]>0))
    return speed,np.concatenate([u*z,u],axis=1)

def restore(p,mu,sd,scale):
    g=abs(p[:2])*scale/sd
    b=np.where(p[:2]<0,-1.,1.)*p[2:]*scale-g*mu
    return g,b

def fit(x,y):
    z,r,mu,sd,scale=normalized(x,y)
    c,closed,rank,s=lift(z,r)
    best=None;trials=0;converged=0
    def fun(p):
        u=z*p[:2]+p[2:]
        return np.sqrt(u[:,0]**2+u[:,1]**2)-r
    def jac(p):return evaluate(z,p)[1]
    for start in starts(c,closed):
        result=least_squares(fun,start,jac=jac,method='lm',max_nfev=200,
                        ftol=1.e-11,gtol=1.e-11,xtol=1.e-11)
        trials+=1;converged+=int(result.success)
        if best is None or result.cost<best.cost:best=result
    g,b=restore(best.x,mu,sd,scale)
    cost=2*best.cost*scale**2
    return g,b,dict(rank=rank,inverse_condition=s[-1]/s[0],unphysical=closed is None,
       converged=best.success,starts=trials,failed=trials-converged,rmse=np.sqrt(cost/len(y)))

def batch(x,speed):
    fits=[fit(a,b) for a,b in zip(x,speed,strict=True)]
    g,b,diagnostics=zip(*fits)
    return np.stack(g),np.stack(b),diagnostics
