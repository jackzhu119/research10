"""S48. Ternary projection discovery. No fixed sensor positions or support size."""
from pathlib import Path
from functools import lru_cache
import subprocess,ctypes,tempfile
import numpy as np
from scipy.optimize import minimize
from inverse_projection import unit,pairs,score,Objective

@lru_cache(maxsize=1)
def native():
    with tempfile.TemporaryDirectory() as tmp:
        target=Path(tmp)/'ternary.so'
        subprocess.run(['g++','-O3','-std=c++17','-fopenmp','-fPIC','-shared',str(Path(__file__).with_name('ternary.cpp')),'-o',str(target)],check=True)
        library=ctypes.CDLL(str(target))
        fn=library.evaluate_edits
        fn.library=library
    f=np.ctypeslib.ndpointer(dtype='float64',flags='C_CONTIGUOUS')
    i=np.ctypeslib.ndpointer(dtype='int64',flags='C_CONTIGUOUS')
    fn.argtypes=5*[ctypes.c_int]+6*[f]+[i,i,f,i,f]
    fn.restype=None
    return fn

@lru_cache(maxsize=64)
def base_edits(d):
    j,k=np.triu_indices(d,1)
    steps=[]
    for a in (1,2):
        steps.extend((i,i,a,0) for i in range(d))
        for b in (1,2):steps.extend((x,y,a,b) for x,y in zip(j,k))
    return np.array(steps,np.int64)

def edits(v):
    # Modulo three on the three allowed values simply enumerates the alternatives.
    idx=base_edits(len(v)).copy()
    i,j,a,b=idx.T
    first=v[i];second=v[j]
    a[:]=(first+1+a)%3-1-first
    b[:]=(second+1+b)%3-1-second
    size=(v!=0).sum()-(first!=0)+(first+a!=0)-(second!=0)+(second+b!=0)
    return idx[size>0]

def apply_edit(v,row):
    new=v.copy()
    i,j,a,b=row;new[i]+=a;new[j]+=b
    return new

class Search:
    def __init__(self,inputs,threads=1):
        use=inputs.subset(inputs.early)
        self.g=np.ascontiguousarray(use.g.transpose(1,2,0))
        self.C=np.ascontiguousarray(use.cov.transpose(1,2,3,0))
        self.pair=tuple(np.ascontiguousarray(t) for t in pairs(use))
        self.threads=threads
        self.d=self.g.shape[1];self.n=self.g.shape[-1]
    def physical(self,k,v):
        cw=np.einsum('ijn,j->in',self.C[k],v)
        return np.ascontiguousarray(cw),np.ascontiguousarray(v@self.g[k]),np.ascontiguousarray(v@cw)
    def radius(self,k,v):
        if not v.any():return np.zeros(self.n)
        _,r,s=self.physical(k,v)
        assert (s>0).all()
        return abs(r)/np.sqrt(s)
    def loss(self,w):
        r=np.maximum(self.radius(0,w[0]),self.radius(1,w[1]))
        i,j,a=self.pair
        z=r[i]+r[j]
        u=np.divide(r[i]-r[j],z,out=np.zeros_like(z),where=z>0)
        return a@(u*u)
    def neighbors(self,w,k):
        updates=edits(w[k]);out=np.empty(len(updates))
        native()(self.n,self.d,len(self.pair[0]),len(updates),self.threads,self.g[k],self.C[k],
                 *self.physical(k,w[k]),self.radius(1-k,w[1-k]),*self.pair,updates,out)
        return updates,out
    def best(self,w,k):
        updates,loss=self.neighbors(w,k)
        j=loss.argmin()
        c=w.copy();c[k]=apply_edit(w[k],updates[j])
        check=self.loss(c)
        np.testing.assert_allclose(check,loss[j],rtol=1e-8,atol=1e-10)
        return check,c,k
    def search(self,first):
        moves=[];history=[]
        w=np.zeros((2,self.d),np.int64)
        value=np.inf
        while True:
            axes=([first] if len(moves)==0 else [1-first]) if len(moves)<2 else [0,1]
            options=[self.best(w,k) for k in axes]
            cost,new,j=min(options,key=lambda x:x[0])
            if len(moves)>=2 and cost>=value:break
            if any(np.array_equal(new,old) for old in history):raise ArithmeticError('Non-decreasing cycle')
            value=cost;w=new;history.append(w.copy())
            moves.append(dict(first=first,iteration=len(moves),changed=j,objective=value,
                              size0=int((w[0]!=0).sum()),size1=int((w[1]!=0).sum())))
        return w,moves

def solve(data,threads=1):
    s=Search(data,threads)
    a,b=[s.search(k) for k in range(2)]
    key=0 if s.loss(a[0])<=s.loss(b[0]) else 1
    w,h=(a,b)[key]
    np.testing.assert_allclose(score(data,w),s.loss(w),atol=1e-10)
    return w,[dict(**r,selected=r['first']==key) for r in a[1]+b[1]]

def continuous(data,w,restricted=True):
    """Allow measured support or all coefficients to move continuously from the chosen vertex."""
    d=w.shape[1];obj=Objective(data)
    bases=[];start=[];length=[]
    f=np.linalg.inv(obj.forward.T)
    for j in range(2):
        ix=np.flatnonzero(w[j]) if restricted else np.arange(d)
        # Precondition inside the active support. The ambient objective is unchanged.
        if restricted:
            C=data.cov[data.early,j].mean(axis=0)[np.ix_(ix,ix)]
            P=np.linalg.inv(np.linalg.cholesky(C)).T
            proj=np.eye(d)[:,ix]@P
        else:proj=obj.forward;P=proj
        bases.append(proj.T@f)
        start.append(np.linalg.solve(P,unit(w)[j,ix]))
        length.append(len(ix))
    def transform(x):return np.stack([q@m for q,m in zip(np.split(x,[length[0]]),bases)])
    def loss(x):
        value,grad=obj(transform(x).ravel())
        return value,np.concatenate([g@m.T for g,m in zip(grad.reshape(2,d),bases)])
    init=np.concatenate(start)
    init_cost=score(data,w)
    np.testing.assert_allclose(loss(init)[0],init_cost,atol=1e-10)
    ans=minimize(loss,init,method='L-BFGS-B',jac=True,options=dict(maxiter=200,maxls=50,ftol=1e-13,gtol=1e-9))
    result=obj.original(transform(ans.x))
    if restricted:
        result[w==0]=0
        result=unit(result)
    value=score(data,result)
    assert value<=init_cost+1e-9
    return result,dict(iterations=ans.nit,success=ans.success,gradient=abs(ans.jac).max(),objective=value)
