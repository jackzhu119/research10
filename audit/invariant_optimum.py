"""S514. Independent finite optimization of the worst-case area change."""
import itertools
import numpy as np
from scipy.optimize import linprog
from first_order import BASE,tab
from invariant_auc import frontier,worst,plans


def program(W,b,r):
    # Cells themselves are variables. Enforce directional symmetry by equations,
    # total retention r, and minimize mass with a positive shift. The negative
    # direction has the same mass under symmetry.
    n=len(b)
    I=np.eye(n*n).reshape(n,n,n*n)
    A=np.stack([np.ones(n*n)]+[I[i,j]-I[j,i]for i in range(n)for j in range(i)])
    rhs=np.zeros(len(A));rhs[0]=r
    c=(b[:,None]>b[None,:]).astype(float).ravel()
    lim=np.asarray(W).ravel()/W.sum()
    h=linprog(c,A_eq=A,b_eq=rhs,bounds=list(zip(np.zeros_like(lim),lim)),method='highs')
    if not h.success:raise ValueError('infeasible quota')
    return h.fun/r


def bounds(w,b):
    n=len(b)
    # Each vertex has its own positive and negative observations. Enumerate
    # shared baselines with ties in addition to the two extreme witnesses.
    v=np.array(list(itertools.product(range(-2,3),repeat=2*n)),float)
    v=np.vstack([v,np.tile([-.5]*n+[0.]*n,(1,1)),np.tile([.5]*n+[0.]*n,(1,1))])
    d=v[:,:n,None]-v[:,None,n:]
    gain=((np.sign(d+b[None,:,None]-b[None,None,:])-np.sign(d))*w[None,:,:]).sum((1,2))/(2*w.sum())
    hi,lo=worst(w,b)
    return len(gain),max(abs(gain.max()-hi),abs(gain.min()+lo))


def run():
    rng=np.random.default_rng(514)
    errors=[];extrema=[];count=0;graphs=0
    for n in range(2,9):
        for h in range(32):
            w=rng.integers(0,8,size=(n,n)).astype(float)
            if not w.sum():w[0,0]=1
            b=rng.integers(0,4,size=n)
            p=plans(w,b);r=p['reciprocal'].sum()/w.sum();z=p['protected'].sum()/w.sum()
            graphs+=1
            if n<=3:
                k,err=bounds(w,b);count+=k;extrema.append(err)
            if r==0:continue
            for mass in sorted(set([r/2,r,z,(z+r)/2])):
                if not mass:continue
                u,a=frontier(w,b,mass)
                np.testing.assert_allclose(u,u.T,rtol=0,atol=1.e-13)
                assert (u<=w+1.e-14).all()and (u>=0).all()
                errors.append(max(abs(u.sum()/w.sum()-mass),abs(program(w,b,mass)-a),max(abs(x-a)for x in worst(u,b))))
    assert max(errors)<1.e-11 and max(extrema)<1.e-11
    result=dict(graphs=graphs,optimization_problems=len(errors),max_difference=max(errors),
             small_graphs=len(extrema),score_vectors=count,extreme_difference=max(extrema))
    tab(514,'validation',[result])
    print(result)


if __name__=='__main__':run()
