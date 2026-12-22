"""Online path-mixture likelihoods and a separately callable scoring audit.

A balanced draw and a complete-path library are two whole-run laws. A
one-half mixture is not a half-and-half prediction at every step. The
component with greater likelihood up to t-1 gets greater weight before t.
Test labels enter only after the last observation, in audit().
"""
from math import lgamma
import numpy as np
from scipy.special import logsumexp
from quota import infer,normalize
from joint_risk import audit_counts

def logpos(a):
    a=np.asarray(a,float)
    return np.log(a,where=a>0,out=np.full_like(a,-np.inf))

def setup(n,library):
    n=np.asarray(n,int);k=len(n);N=sum(n)
    if (k<2 or n.min()<1 or library.ndim!=2 or not len(library) or library.shape[1]!=N or
        not np.issubdtype(library.dtype,np.integer) or library.min()<0 or library.max()>=k):
        raise ValueError('Invalid library')
    paths,counts=np.unique(library,axis=0,return_counts=True)
    phi=np.eye(k)[paths]
    if not (phi.sum(1)==n).all():raise ValueError('Library and quota disagree')
    return phi,counts/counts.sum()

def previous(a):
    return np.concatenate([np.zeros_like(a[:,:1]),a[:,:-1]],axis=1)

def online(scores,n,library):
    x=np.asarray(scores,float);phi,w=setup(n,library)
    if (x.ndim!=3 or len(x)==0 or not 0<x.shape[1]<=sum(n) or x.shape[-1]!=len(n)
          or not np.isfinite(x).all()):raise ValueError('Score stream')
    phi=phi[:,:x.shape[1]]
    pi=np.asarray(n)/sum(n)
    raw=normalize(x+np.log(pi))
    quota=infer(x,n)
    qprior=quota['past']
    qz=np.cumsum(quota['increment']+logsumexp(x+np.log(pi),axis=2),axis=1)
    np.testing.assert_allclose(quota['prefix'],normalize(x+qprior),atol=1.e-10)
    np.testing.assert_allclose(qz,logsumexp(qprior+x,axis=2).cumsum(1),atol=1.e-10)
    # State posterior on paths before seeing the current EEG.
    ell=np.einsum('ntk,btk->btn',phi,x)
    ending=np.cumsum(ell,axis=1)
    start=previous(ending)
    dz=logsumexp(ending+np.log(w),axis=2)
    dprior=logsumexp((start+np.log(w))[:,:,:,None],b=phi.transpose(1,0,2)[None],axis=2)-previous(dz)[:,:,None]
    mprior=normalize(np.logaddexp(qprior+previous(qz)[:,:,None],dprior+previous(dz)[:,:,None]))
    qslot=np.broadcast_to(np.log(pi),x.shape)
    # Form integer vote ties before converting to logs. No floating tie-breaking
    # by arbitrary order of templates at t=0.
    votes=np.eye(len(n))[library[:,:x.shape[1]]].mean(0)
    dslot=np.broadcast_to(logpos(votes),x.shape)
    mslot=np.logaddexp(qslot,dslot)-np.log(2.)
    dprior[:,0]=dslot[:,0];mprior[:,0]=mslot[:,0]
    result={}
    for method,before,slot,F in [('quota',qprior,qslot,qz),('library',dprior,dslot,dz),
            ('mixture',mprior,mslot,np.logaddexp(qz,dz)-np.log(2.))]:
        now=normalize(before+x)
        np.testing.assert_allclose(logsumexp(before,axis=2),0,atol=1.e-10)
        np.testing.assert_allclose(slot[:,0],before[:,0],atol=1.e-10)
        np.testing.assert_allclose(F,np.cumsum(logsumexp(before+x,axis=2),axis=1),atol=1.e-10)
        result[method]=dict(slot=slot,past=before,now=now,F=F,unary=raw)
    return result

def conditional(y,n,library):
    """Exact design probabilities conditional on revealed labels up to t-1."""
    k=len(n);phi,w=setup(n,library)
    v=audit_counts(y,n)
    q=logpos(v)
    qprob=np.cumsum(q[np.arange(len(y)),y])
    N=sum(n)
    np.testing.assert_allclose(qprob[-1],sum(lgamma(j+1) for j in n)-lgamma(N+1),atol=1.e-10)
    matched=np.cumprod(phi[:,np.arange(N),y],axis=1)
    supported=matched[:,-1].any()
    active=np.column_stack([np.ones(len(w)),matched[:,:-1]])*w[:,None]
    u=logpos(np.einsum('ntk,nt->tk',phi,active))
    joint=q+np.r_[0.,qprob[:-1]][:,None]
    m=normalize(np.logaddexp(joint,u))
    mix_end=np.logaddexp(qprob[-1],logpos(w@matched[:,-1]))-np.log(2.)
    np.testing.assert_allclose(m[np.arange(N),y].sum(),mix_end,atol=1.e-9)
    result=dict(quota=q,mixture=m)
    if supported:result['library']=normalize(u)
    return result

def audit(y,z,dist,v):
    i=np.arange(len(y))
    def selected(a):return a[i,y]
    def accuracy(a):
        best=(a==a.max(1,keepdims=True))
        return selected(best)/best.sum(1)
    base=np.log(z.shape[-1])
    total=selected(dist['now'])+base
    old=selected(dist['past'])+base
    choice=selected(z)-logsumexp(v+z,axis=1)
    current=total-old;history=current-choice
    s=-selected(v)
    if not np.isfinite(np.array([s,current,old,choice])).all():raise ValueError('No support')
    np.testing.assert_allclose(np.cumsum(current),np.cumsum(selected(z))-dist['F'],atol=1.e-9)
    np.testing.assert_allclose(history,logsumexp(v+z,axis=1)-logsumexp(z+dist['past'],axis=1),atol=1.e-9)
    if np.max(np.cumsum(current-s))>1.e-8 or np.max(choice-s)>1.e-8:raise ArithmeticError('Path bound')
    return dict(total=total,old=old,current=current,choice=choice,history=history,
         surprisal=s,forced=(np.isfinite(v).sum(1)==1),unary_score=selected(dist['unary'])+base,
         slot=accuracy(dist['slot']),past=accuracy(dist['past']),now=accuracy(dist['now']),
         unary=accuracy(dist['unary']))
