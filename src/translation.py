"""S155. Exact causal conditioning with an unknown common feature shift.

Let m_j denote class means after subtracting their equal-weight mean, x_i
the similarly centered observations and P a shared precision. Assume
x_i = d + m_{y_i} + noise_i, independent Gaussian noise given constant d
and the actions in a known random permutation. Define R_ij=x_i P m_j'
and G_jl=m_j P m_l'. The ordinary log emissions are R_ij - G_jj / 2.

Integrate exp(-sum_i ||x_i-m_{y_i}-d||_P^2 / 2) over d with flat measure.
Terms independent of the assignment cancel at any prefix length n. The
only addition to the ordinary path score is

  (-sum_i R_i @ c + c' G c / 2) / n,

where c counts assigned classes. Completed groups cancel in both terms
because sum_j m_j = 0. Keep ordinary forward messages and apply this
potential only at the queried endpoint, never recursively at each step.
All previous observations enter sum_i R_i and n. Marginalize each
current action separately. Only observed information is needed.

The first decision is uniform. Adding the same class-score vector to R_i
at every i cancels path by path. This is a statement about the specified
location family, not about having correct probabilities for real EEG.
"""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.special import softmax,logsumexp
from scipy.optimize import brentq
from mi_four import fit,tangent
from quota import apply,normalize,states,collect

def slope(logits,y):
    x=np.asarray(logits,float)
    y=np.asarray(y,int)
    if x.ndim!=2 or len(x)!=len(y) or not len(y) or not np.isfinite(x).all():raise ValueError
    if np.min(y)<0 or np.max(y)>=x.shape[1]:raise ValueError
    # Gamma(2,1), negative log posterior has derivative
    # 1 - 1/a + sum_i E_{softmax(a*x_i)}[x_ij - x_i,y_i].
    delta=x-x[np.arange(len(y)),y,None]
    def equation(a):return a*(1+np.sum(softmax(a*delta,axis=1)*delta))-1
    hi=1.
    while equation(hi)<0:hi*=2
    return brentq(equation,0.,hi,xtol=1.e-13)

def oof(c,y,k):
    if len(c)!=len(y) or len(c)<k*5:raise ValueError
    s=np.zeros((len(c),k));fold=np.full(len(c),-1)
    packets=np.arange(len(c))//k
    for i,g in enumerate(np.array_split(np.unique(packets),5)):
        j=np.isin(packets,g)
        assert (fold[j]<0).all()
        s[j]=fit(c[~j],y[~j],k).predict(c[j]);fold[j]=i
    assert min(fold)>=0 and max(fold)==4
    return s,fold

@dataclass
class Joint:
    model:object
    center:np.ndarray
    G:np.ndarray
    a:float
    held:np.ndarray
    fold:np.ndarray
    def predict(self,x):
        m=self.model
        w=m.w-m.w.mean(0)
        z=(tangent(x,m.r)-self.center)@w.T
        np.testing.assert_allclose(normalize(z-.5*np.diag(self.G)),normalize(m.predict(x)),atol=1.e-9,rtol=1.e-9)
        return z

def train(c,y,k):
    held,fold=oof(c,y,k)
    m=fit(c,y,k)
    t=tangent(c,m.r)
    a=slope(held,y)
    means=np.stack([t[y==j].mean(0) for j in range(k)])
    center=means.mean(0)
    g=(m.w-m.w.mean(0))@(means-center).T
    np.testing.assert_allclose(g,g.T,atol=1.e-9)
    return Joint(m,center,(g+g.T)/2,a,held,fold)

@lru_cache(maxsize=10)
def edges(k):
    if k<2 or k>10:raise ValueError
    info=[];src=np.zeros((1,k))
    for i,e in enumerate(states((1,)*k)):
        c=src[e.source]+np.eye(k)[e.label]
        end=np.empty((e.m,k));end[e.target]=c
        np.testing.assert_array_equal(end[e.target],c)
        assert np.max(end)==1 and (end.sum(1)==i+1).all()
        info.append((e,src,end))
        src=end
    return info

def _step(x,g):
    return x-.5*np.diag(g)

def exact(r,g,*,partial_reference=False):
    """Return prefix and one-step-ahead marginals for a known reset.

    partial_reference=True is a diagnostic that forgets each completed
    packet, removing evidence for a persistent feature shift.
    """
    r=np.asarray(r,float);g=np.asarray(g,float);n,k=r.shape
    if n==0 or g.shape!=(k,k) or not np.isfinite(r).all() or not np.isfinite(g).all():raise ValueError
    if not np.allclose(g.sum(0),0.,rtol=0,atol=1.e-8) or not np.allclose(g,g.T,atol=1.e-9):
        raise ValueError('Uncentered or invalid Gram')
    r=r-r.mean(1,keepdims=True)
    h=(n+k-1)//k
    z=np.zeros((h*k,k));z[:n]=r
    y=z.reshape(h,k,k)
    total=z.cumsum(0).reshape(h,k,k) if not partial_reference else y.cumsum(1)
    length=np.arange(1,h*k+1).reshape(h,k)
    if partial_reference:length[:]=np.arange(1,k+1)
    x=_step(y,g);output=np.empty_like(y);past=np.empty_like(y)
    mass=np.zeros((1,h))
    for i,(e,src,end) in enumerate(edges(k)):
        joint=mass[e.source]+e.weight[:,None]
        def adj(j,count):
            quad=np.sum((count@g)*count,axis=1)
            return (.5*quad[:,None]-count@total[:,j].T)/length[:,j]
        if i==0:past[:,i]=-np.log(k)
        else:
            prior=joint+adj(i-1,src)[e.source]
            past[:,i]=normalize(collect(prior,e.label,k).T)
        local=joint+x[:,i].T[e.label]
        observed=local+adj(i,end)[e.target]
        output[:,i]=normalize(collect(observed,e.label,k).T)
        mass=normalize(collect(local,e.target,e.m).T).T
    # Analytic ties at the cold start must survive numerical roundoff.
    output[0,0]=-np.log(k)
    if partial_reference:output[:,0]=-np.log(k)
    return dict(prefix=output.reshape(-1,k)[:n],past=past.reshape(-1,k)[:n])

def center_prefix(r,g,how):
    """Plug-in LDA with one estimated shift for each observed prefix.

    The assignment marginal is evaluated at that same plug-in shift for
    every observed trial of the current group, not at stale past shifts.
    """
    x=_step(r,g);n,k=x.shape
    before=np.vstack([np.zeros(k),r.cumsum(0)])
    starts=np.arange(n)//k*k
    idx={'previous':np.arange(n),'complete':starts,'inclusive':np.arange(1,n+1)}[how]
    avg=before[idx]/np.maximum(idx[:,None],1)
    unary=normalize(x-avg)
    if how=='inclusive':unary[0]=-np.log(k) if np.ptp(np.diag(g))==0 else unary[0]
    # Each partial permutation of length i+1 uses each occupied column once.
    # Subtracting avg is equivalent to a linear terminal count potential.
    h=(n+k-1)//k;pad=np.zeros((h*k,k));pad[:n]=x
    means=np.zeros_like(pad);means[:n]=avg
    y=pad.reshape(h,k,k);means=means.reshape(h,k,k)
    out=np.empty_like(y);mass=np.zeros((1,h))
    for i,(e,_,end) in enumerate(edges(k)):
        local=mass[e.source]+e.weight[:,None]+y[:,i].T[e.label]
        observed=local-(end@means[:,i].T)[e.target]
        out[:,i]=normalize(collect(observed,e.label,k).T)
        mass=normalize(collect(local,e.target,e.m).T).T
    return unary,out.reshape(-1,k)[:n]

def alternatives(r,g,a):
    k=r.shape[1];out={}
    if a<=0:raise ValueError
    for tag,t in [('raw',1.),('cal',a)]:
        s=_step(t*r,t*g)
        out[tag]=normalize(s)
        out[tag+'_prefix']=apply(s,[1]*k)['prefix']
        out[tag+'_shifted']=apply(s,[1]*k,offset=1)['prefix']
    x=a*r;u=a*g
    for tag in ['previous','complete','inclusive']:
        out[tag],out[tag+'_prefix']=center_prefix(x,u,tag)
    c=exact(x,u);out['exact']=c['prefix'];out['past']=c['past']
    out['wrong']=np.vstack([np.full(k,-np.log(k)),exact(x[1:],u)['prefix']])
    out['single_group']=exact(x,u,partial_reference=True)['prefix']
    # A full group's likelihood is invariant to a common location shift.
    for m in ['previous_prefix','inclusive_prefix','complete_prefix','exact','single_group']:
        np.testing.assert_allclose(out[m][k-1::k],out['cal_prefix'][k-1::k],rtol=1.e-9,atol=1.e-9)
    return out
