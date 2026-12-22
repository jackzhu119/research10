"""S179. Audit scheduled evidence without giving the predictor any action names.

Let u be the current unary probabilities restricted to the auditor's
eligible set A, h the log reweighting predictable from older observations,
and rho=softmax_A(h). The within-choice increment is

  [h_y - mean_A(h)] - KL(U_A||rho) - log(|A| <u,rho>).

The first term averages to zero under the predictable uniform null.
For each nonconstant choice, divide the first term by range_A(h).
Conditional mean zero and range length one give conditional MGF at most
exp(lambda^2/8) by Hoeffding's lemma. Multiplication along the run and
integration against the standard normal density give the stated e-value.
An arithmetic mean of e-values is valid without assuming independent runs.
This does not test the conditional null if h is learned on the same labels
or computed from future evidence. A non-rejection never proves randomness.
"""
from functools import lru_cache
from itertools import permutations,product
import numpy as np
from scipy.special import logsumexp
from choice_score import eligible,restrict

@lru_cache(maxsize=8)
def perms(k):
    if not 2<=k<=6:raise ValueError('Too many explicit permutations')
    return np.array(list(permutations(range(k))))

def normalize(x):return x-logsumexp(x,axis=-1,keepdims=True)

def earlier(x,k,j,offset):
    """Only first j rows of this group. No current likelihood or labels."""
    if x.ndim!=3 or x.shape[1:]!=(j,k) or offset.shape!=(len(x),k) or not 0<=j<k:raise ValueError
    if not j:return np.zeros_like(offset)
    p=perms(k);v=x-offset[:,None]
    q=v[:,np.arange(j),p[:,:j]].sum(-1)
    return np.stack([logsumexp(q[:,p[:,j]==r],axis=1) for r in range(k)],axis=-1)

def prior(r,G,scale,center=True):
    """Independent reconstruction of S155 'previous' or 'cal', complete packets."""
    r=np.asarray(r,float);n,k=r.shape
    if n%k or not np.isfinite(r).all() or G.shape!=(k,k) or not scale>0:raise ValueError('Bad stream')
    raw=scale*(r-.5*np.diag(G))
    offset=np.zeros_like(r)
    if center:offset[1:]=np.cumsum(r[:-1]*scale,axis=0)/np.arange(1,n)[:,None]
    chunks=raw.reshape(-1,k,k)
    h=np.zeros_like(raw)
    for j in range(k):h[j::k]=earlier(chunks[:,:j],k,j,offset[j::k])
    return raw,offset,h

def terms(y,score,h):
    n,k=score.shape
    A=eligible(y,k);m=A.sum(1);rows=np.arange(n)
    lp=normalize(score);q=normalize(score+h)
    u,mu=restrict(lp,A);rho,_=restrict(h,A);post,mq=restrict(q,A)
    alignment=h[rows,y]-np.where(A,h,0.).sum(1)/m
    penalty=-np.log(m)-np.where(A,rho,0.).sum(1)/m
    interaction=-np.log(m)-logsumexp(u+rho,axis=1)
    choice=post[rows,y]-u[rows,y]
    total=q[rows,y]-lp[rows,y]
    np.testing.assert_allclose(alignment-penalty+interaction,choice,atol=1e-11,rtol=1e-10)
    np.testing.assert_allclose(mq-mu+choice,total,atol=1e-11,rtol=1e-10)
    minimum=np.where(A,h,np.inf).min(1)
    span=np.where(A,h,-np.inf).max(1)-minimum
    nonconstant=(span>0)&(m>1)&(m<k)
    # Subtract a common minimum for numerical stability.
    a=h-minimum[:,None]
    z=a[rows,y]-np.where(A,a,0.).sum(1)/m
    z=np.divide(z,span,out=np.zeros_like(z),where=nonconstant)
    assert abs(z).max()<=1+1e-10 and min(penalty)>-1e-10
    S=z.sum();V=nonconstant.sum()/4
    ev=.5*(S*S/(1+V)-np.log1p(V))
    return dict(total=total,mass=mq-mu,choice=choice,alignment=alignment,penalty=penalty,
        interaction=interaction,predictable=alignment-penalty),ev

def match(y,raw,offset,h,same_position=False):
    """Interaction for every later donor with recipient prefix and true choice held fixed."""
    n,k=raw.shape
    A=eligible(y,k);m=A.sum(1)
    rho,_=restrict(h,A)
    i=np.arange(n)
    keep=(y[:,None]==y[None,:])&(i[:,None]//k<i[None,:]//k)
    if same_position:keep&=(i[:,None]%k==i[None,:]%k)
    receiver,donor=np.nonzero(keep)
    if not len(receiver):return np.full(n,np.nan)
    scores=raw[donor]-offset[receiver]
    u,_=restrict(scores,A[receiver])
    interaction=-np.log(m[receiver])-logsumexp(u+rho[receiver],axis=1)
    count=np.bincount(receiver,minlength=n)
    value=np.bincount(receiver,weights=interaction,minlength=n)
    return np.divide(value,count,out=np.full(n,np.nan),where=count>0)

def exact_cases(k,s=.5):
    # Enumerate both possible dependence structures from S163.
    p=perms(k);x=np.array(list(product(range(k),repeat=k)))
    n=len(x)
    emit=np.eye(k)*s+(1-s)/k;raw=np.log(emit[x]).reshape(-1,k)
    a,b,h=prior(raw,np.zeros((k,k)),1.,False)
    out=[]
    for law in ('independent','common_noise'):
        means={}
        for z in p:
            prob=(emit[x,z].prod(1) if law=='independent' else
                  s*(x==z).all(1)+(1-s)/k*(x==x[:,:1]).all(1))
            assert abs(prob.sum()-1)<1e-12
            values,_=terms(np.tile(z,n),a-b,h)
            for name,r in values.items():means[name]=means.get(name,0)+prob@r.reshape(-1,k).mean(1)/len(p)
        if abs(means['alignment'])>1e-11:raise AssertionError('Predictability null')
        out.append(dict(k=k,law=law,**means))
    return out
