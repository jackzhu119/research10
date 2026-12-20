"""S49. Every one- and two-coordinate ternary proposal across two axes."""
from functools import lru_cache
import itertools,ctypes
import numpy as np
from ternary import Search,apply_edit,edits,native
from inverse_projection import score

@lru_cache(maxsize=1)
def cross_op():
    # Keep the same compiled library alive as the single-axis objective.
    fn=native().library.cross_edits
    f=np.ctypeslib.ndpointer(dtype='float64',flags='C_CONTIGUOUS')
    i=np.ctypeslib.ndpointer(dtype='int64',flags='C_CONTIGUOUS')
    fn.argtypes=5*[ctypes.c_int]+[f,f,i,i,f,f]
    fn.restype=None
    return fn

def combinations(a,b,pair,threads):
    n=a.shape[1]
    assert b.shape[1]==n
    out=np.empty((len(a),len(b)))
    cross_op()(n,len(a),len(b),len(pair[0]),threads,np.ascontiguousarray(a),np.ascontiguousarray(b),*pair,out)
    return out

def unary(v):
    return np.stack([apply_edit(v,e) for e in edits(v) if e[3]==0])

class Joint(Search):
    def group(self,k,choices):
        y=np.ascontiguousarray(choices,dtype=float)
        keep=np.flatnonzero(np.any(y!=0,axis=0))
        u=y[:,keep]
        numerator=u@self.g[k,keep]
        v=self.C[k][np.ix_(keep,keep,np.arange(self.n))]
        second=(u[:,:,None]*u[:,None,:]).reshape(len(y),-1)@v.reshape(len(keep)**2,self.n)
        assert np.all(second>0)
        return np.ascontiguousarray(abs(numerator)/np.sqrt(second))
    def joint(self,w):
        axis0=unary(w[0]);axis1=unary(w[1])
        def radii(k,v,choices):
            cw,num,var=self.physical(k,v)
            row,ch=np.nonzero(choices-v)
            assert np.array_equal(row,np.arange(len(choices)))
            shift=(choices-v)[row,ch,None]
            s=var+shift*(2*cw[ch]+shift*self.C[k,ch,ch])
            assert np.all(s>0)
            return abs(num+shift*self.g[k,ch])/np.sqrt(s)
        z=combinations(radii(0,w[0],axis0),radii(1,w[1],axis1),self.pair,self.threads)
        t,r=np.unravel_index(z.argmin(),z.shape)
        v=np.stack([axis0[t],axis1[r]])
        val=self.loss(v)
        np.testing.assert_allclose(val,z[t,r],atol=1e-10,rtol=1e-8)
        return val,v,2
    def options(self,w):
        return [self.best(w,k) for k in (0,1)]+[self.joint(w)]
    def joint_descent(self,first):
        w=np.zeros((2,self.d),np.int64)
        records=[];value=np.inf
        for k in (first,1-first):
            value,w,j=self.best(w,k)
            records.append(dict(first=first,iteration=len(records),objective=value,kind=j,terminal=False,
                                nnz0=np.count_nonzero(w[0]),nnz1=np.count_nonzero(w[1])))
        while True:
            candidates=self.options(w)
            b,u,j=min(candidates,key=lambda z:z[0])
            final=b>=value
            if not final:w=u;value=b
            records.append(dict(first=first,iteration=len(records),objective=value,kind=j,terminal=bool(final),
                      nnz0=np.count_nonzero(w[0]),nnz1=np.count_nonzero(w[1]),best_x=candidates[0][0],
                      best_y=candidates[1][0],best_joint=candidates[2][0]))
            if final:break
        return w,records
    def solve_joint(self):
        pairs=[self.joint_descent(k) for k in range(2)]
        best=min(range(2),key=lambda j:self.loss(pairs[j][0]))
        return pairs[best][0],[dict(**record,selected=j==best) for j,(_,h) in enumerate(pairs) for record in h]
    def certify(self,w):
        sites=np.flatnonzero(np.any(w!=0,axis=0))
        cost=self.loss(w)
        if len(sites)>6:return dict(sites=len(sites),measured=cost)
        vectors=[]
        for x in itertools.product([-1,0,1],repeat=len(sites)):
            if next((c for c in x if c!=0),0)==1:vectors.append(x)
        q=np.zeros((len(vectors),self.d));q[:,sites]=np.array(vectors)
        scores=combinations(self.group(0,q),self.group(1,q),self.pair,self.threads)
        i,j=np.unravel_index(scores.argmin(),scores.shape)
        optimum=self.loss(np.stack([q[i],q[j]]))
        np.testing.assert_allclose(scores[i,j],optimum,atol=1e-10)
        assert optimum<=cost+1e-10
        return dict(sites=len(sites),pairs=len(vectors)**2,measured=cost,
                restricted_optimum=optimum,subspace_excess=cost-optimum,
                restricted_optima=int(np.isclose(scores,optimum,rtol=1e-10,atol=1e-12).sum()))
