"""Continuous inversion of two linear EEG projections from stop times.

The optimizer consumes only centered terminal sums, past covariance matrices,
block identities and administrative censoring. Axis naming is a separate step.
"""
from dataclasses import dataclass
import itertools
import numpy as np
from scipy.optimize import minimize

@dataclass
class Design:
    g: np.ndarray
    cov: np.ndarray
    block: np.ndarray
    early: np.ndarray
    def __post_init__(self):
        n,p,d=self.g.shape
        assert p==2 and (n,p,d,d)==self.cov.shape
        assert (n,)==self.block.shape==self.early.shape and self.early.dtype==bool
        assert np.isfinite(self.g).all() and np.isfinite(self.cov).all()
    def subset(self,use):
        return Design(self.g[use],self.cov[use],self.block[use],self.early[use])
    def transform(self,A):
        return Design(self.g@A,A.T@self.cov@A,self.block,self.early)

def unit(w):
    return w/np.linalg.norm(w,axis=-1,keepdims=True)

def project(data,w):
    w=unit(w)
    num=np.einsum('nad,ad->na',data.g,w)
    var=np.einsum('naij,ai,aj->na',data.cov,w,w)
    if not (var>0).all():raise ValueError('Degenerate reference')
    return num/np.sqrt(var)

def edges(v):
    x,y=v.T
    return 1+np.column_stack([x,-x,y,-y]).argmax(1)

def pairs(data):
    left=[];right=[];mass=[]
    for b in np.unique(data.block):
        rows=np.where((data.block==b)&data.early)[0]
        if len(rows)<2:continue
        i,j=np.triu_indices(len(rows),1)
        left.append(rows[i]);right.append(rows[j]);mass.append(np.full(len(i),1./len(i)))
    if not mass:raise ValueError('At least one pair of uncensored events required')
    return np.concatenate(left),np.concatenate(right),np.concatenate(mass)/len(mass)

def score(data,w):
    i,j,a=pairs(data)
    r=abs(project(data,w)).max(1)
    denom=r[i]+r[j]
    frac=np.divide(r[i]-r[j],denom,out=np.zeros(len(i)),where=denom>0)
    return a@(frac**2)

class Objective:
    def __init__(self,data):
        y=data.subset(data.early)
        self.i,self.j,self.mass=pairs(y)
        self.n,self.p,self.d=y.g.shape
        transform=np.linalg.inv(np.linalg.cholesky(y.cov.mean(axis=(0,1)))).T
        self.forward=transform
        self.g=np.ascontiguousarray(y.g@transform)
        self.C=np.ascontiguousarray(transform.T@y.cov@transform)
        self.rows=np.arange(self.n)
    def original(self,b):
        return unit(np.reshape(b,(self.p,self.d))@self.forward.T)
    def __call__(self,b):
        w=b.reshape(2,self.d)
        # d log |v| / dw = g/(g'w) - Cw/(w'Cw), on the selected face.
        num=np.einsum('nad,ad->na',self.g,w)
        cw=np.einsum('naij,aj->nai',self.C,w)
        var=np.einsum('nai,ai->na',cw,w)
        s=np.abs(num)/np.sqrt(var)
        a=(s[:,1]>s[:,0]).astype(np.intp)
        k=(self.rows,a)
        radius=s[k]
        plus=radius[self.i]+radius[self.j]
        frac=np.divide(radius[self.i]-radius[self.j],plus,out=np.zeros_like(plus),where=plus>0)
        loss=self.mass@(frac**2)
        # The derivative of squared relative gap with respect to log r_i.
        pair_weight=self.mass*frac*(1-frac**2)
        influence=np.bincount(self.i,weights=pair_weight,minlength=self.n)-np.bincount(self.j,weights=pair_weight,minlength=self.n)
        first=np.divide(influence,num[k],out=np.zeros(self.n),where=num[k]!=0.)
        second=influence/var[k]
        grad=np.empty_like(w)
        for j in (0,1):
            q=(a==j)
            grad[j]=(first*q)@self.g[:,j,:]-(second*q)@cw[:,j,:]
        return loss,grad.ravel()

def solve(data,seed,starts=24):
    obj=Objective(data)
    rng=np.random.default_rng(seed)
    runs=[]
    for j in range(starts):
        b=unit(rng.normal(size=(2,obj.d)))
        r=minimize(obj,b.ravel(),jac=True,method='L-BFGS-B',
                   options=dict(maxiter=200,maxls=50,ftol=1e-13,gtol=1e-9))
        if not np.isfinite(r.fun):raise ArithmeticError(r.message)
        w=obj.original(r.x)
        runs.append(dict(cost=float(r.fun),start=j,steps=r.nit,success=bool(r.success),
                         max_gradient=float(abs(r.jac).max()),w=w))
    use=min(runs,key=lambda q:q['cost'])
    np.testing.assert_allclose(score(data,use['w']),use['cost'],atol=1e-10)
    return use,runs

# Matrices act on row vectors of predicted xy. Labels enter neither solve nor score.
ORIENTATIONS=np.array([np.eye(2)[:,p]*np.asarray(s) for p in ((0,1),(1,0))
                       for s in itertools.product([1.,-1.],repeat=2)])

def orient(v,prompt,mask):
    vals=np.array([np.sum(edges(v[mask]@a)==prompt[mask]) for a in ORIENTATIONS])
    return ORIENTATIONS[vals==vals.max()],vals

def agree(v,labels,transforms):
    return np.mean([edges(v@q)==labels for q in transforms],axis=0)

def cosines(w,true):
    m=abs(unit(w)@unit(true).T)
    return max([np.diag(m),np.diag(m[:,::-1])],key=np.mean)
