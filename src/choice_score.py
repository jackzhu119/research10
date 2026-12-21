"""S163. Audit fixed forecasts on permutation packets with revealed prefixes.

A_t excludes actions already used in this packet. Given the true prefix,
a uniform permutation and independent emissions with known class-conditional
densities, the true probability on A_t is u_A, the unary posterior restricted
to A_t. The causal posterior p that never receives the prefix has p_A after
restriction. Conditional expectation over Y_t given the true prefix and X_1:t
of log(p_A[Y_t]/u_A[Y_t]) is -KL(u_A || p_A). In contrast the expectation
of log(p[Y_t]/u[Y_t]) given X_1:t alone is KL(p || u). Hence the mass term
can exceed the entire marginal gain. Neither expectation is pointwise.
The accounting identity itself makes no distributional assumptions.
"""
import itertools
import numpy as np
from scipy.special import logsumexp
from quota import normalize,apply,winners,infer

def eligible(y,k):
    """Evaluation only. Include just the classes unused before each row."""
    y=np.asarray(y)
    if k<2 or not len(y) or y.ndim!=1 or len(y)%k or not np.issubdtype(y.dtype,np.integer):
        raise ValueError('Expected complete permutation sequences')
    a=y.reshape(-1,k)
    if not np.all(np.sort(a,axis=1)==np.arange(k)):raise ValueError('Not a sequence of permutations')
    hot=np.eye(k,dtype=int)[a]
    used=hot.cumsum(axis=1)-hot
    return used.reshape(-1,k)==0

def restrict(lp,A):
    if lp.shape!=A.shape or not np.isfinite(lp).all() or not A.any(axis=1).all():raise ValueError
    z=np.where(A,lp,-np.inf)
    mass=logsumexp(z,axis=1)
    return z-mass[:,None],mass

def metrics(y,lp,A=None):
    lp=np.asarray(lp,float);n,k=lp.shape
    np.testing.assert_allclose(logsumexp(lp,axis=1),0,atol=1.e-9)
    if A is None:A=eligible(y,k)
    row=np.arange(n);r=A.sum(axis=1)
    if not A[row,y].all():raise ValueError
    c,mass=restrict(lp,A)
    def brier(x):
        z=np.exp(x)
        return (z*z).sum(1)+1-2*z[row,y]
    total=lp[row,y]+np.log(k)
    ceiling=np.log(k/r);choice=c[row,y]+np.log(r)
    np.testing.assert_allclose(total,ceiling+mass+choice,atol=1.e-11,rtol=1.e-11)
    return dict(total=total,ceiling=ceiling,mass=mass,choice=choice,
         allowed_probability=np.exp(mass),accuracy=100*winners(lp)[row,y],
         choice_accuracy=100*winners(c)[row,y],choice_chance=100/r,brier=brier(lp),
         choice_brier=brier(c),choice_uniform_brier=1-1/r)

def differences(y,base,post,A=None):
    k=base.shape[1]
    if A is None:A=eligible(y,k)
    u,v=metrics(y,base,A),metrics(y,post,A)
    a,_=restrict(base,A);b,_=restrict(post,A)
    vals={q:v[q]-u[q] for q in ['total','mass','choice','accuracy','choice_accuracy','brier','choice_brier']}
    vals['restricted_kl']=(np.exp(a)*(np.where(A,a,0)-np.where(A,b,0))).sum(1)
    vals['marginal_kl']=(np.exp(post)*(post-base)).sum(1)
    vals['choice_residual']=vals['choice']+vals['restricted_kl']
    vals['total_residual']=vals['total']-vals['marginal_kl']
    return vals

def exhaustive(k,s=.5):
    """The shared contaminant counterexample has exactly the same unary law.

    Independent case: every observation is either correct or uniform.
    Shared case: a common Bernoulli gives *all* correct or one independent
    uniform symbol repeated for the whole group. Same u, different joint.
    """
    if not 0<s<1 or k not in (2,3,4):raise ValueError
    y=np.array(list(itertools.permutations(range(k))))
    x=np.array(list(itertools.product(range(k),repeat=k)))
    u=np.eye(k)*s+(1-s)/k
    lp=np.log(u[x])
    pred=infer(lp,[1]*k)['prefix']
    E=k*len(x)
    for case in ['independent','common_noise']:
        means={};total=0.
        for z in y:
            prob=(np.prod(u[x,z],axis=1) if case=='independent' else
                    s*np.all(x==z,axis=1)+(1-s)/k*np.all(x==x[:,:1],axis=1))
            np.testing.assert_allclose(prob.sum(),1)
            t=np.tile(z,len(x))
            for j in range(k):
                np.testing.assert_allclose(np.bincount(x[:,j],weights=prob,minlength=k),u[z[j]],atol=1.e-14)
            d=differences(t,lp.reshape(E,k),pred.reshape(E,k))
            for key,val in d.items():
                means[key]=means.get(key,0.)+np.dot(val.reshape(-1,k).mean(1),prob)/len(y)
            total+=prob.sum()/len(y)
        np.testing.assert_allclose(total,1)
        if case=='independent':
            np.testing.assert_allclose([means['choice_residual'],means['total_residual']],0.,atol=1.e-13)
        yield dict(k=k,case=case,observations=len(x),permutations=len(y),**means)
