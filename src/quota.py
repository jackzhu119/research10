"""S144. Exact filtering for a known multiset of classes in random order.

The state is how many times each class has occurred, *marginalized*, not
the agent's guesses. The probability of drawing j at state n is proportional
to quota[j] - n[j]. This does not require scores of the future observations.
Likelihoods are specified up to a common row constant. No calibration is implied.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import numpy as np
from scipy.special import logsumexp

def normalize(s):
    return s-logsumexp(s,axis=-1,keepdims=True)

def winners(s):
    best=s==s.max(-1,keepdims=True)
    return best/best.sum(-1,keepdims=True)

@dataclass
class Step:
    source:np.ndarray
    target:np.ndarray
    label:np.ndarray
    weight:np.ndarray
    n:int
    m:int

@lru_cache(maxsize=16)
def states(quota):
    if not quota or min(quota)<=0 or any(int(x)!=x for x in quota):raise ValueError
    n=sum(quota);s=[{} for _ in range(n+1)]
    for x in product(*(range(int(h)+1) for h in quota)):
        layer=s[sum(x)];layer[x]=len(layer)
    result=[]
    for t in range(n):
        u=[];v=[];label=[];w=[]
        for key,i in s[t].items():
            for j,c in enumerate(quota):
                if key[j]==c:continue
                x=list(key);x[j]+=1
                u.append(i);v.append(s[t+1][tuple(x)]);label.append(j);w.append((c-key[j])/(n-t))
        step=Step(np.array(u),np.array(v),np.array(label),np.log(w),len(s[t]),len(s[t+1]))
        np.testing.assert_allclose(np.bincount(step.source,weights=w),1.)
        result.append(step)
    return result

def collect(log_weight,index,n):
    """Grouped log-sum-exp over edges; batch in the trailing axis."""
    out=np.full((n,log_weight.shape[1]),-np.inf)
    np.logaddexp.at(out,index,log_weight)
    return out

def infer(logits,quota,*,smooth=False):
    """logits [batch, observed prefix, K]. No true/predicted labels are input.

    Returns log probabilities at each arrival, its pre-observation prediction,
    the log likelihood ratio to an iid design, and optionally smoothed
    marginals. The last objects may see future evidence ONLY when smooth=True.
    """
    x=np.asarray(logits,float);q=tuple(quota)
    if x.ndim!=3 or x.shape[-1]!=len(q) or not (1<=x.shape[1]<=sum(q)) or not np.isfinite(x).all():
        raise ValueError('Invalid likelihood matrix')
    edges=states(q);B,T,K=x.shape
    posterior=np.empty_like(x);past=np.empty_like(x);inc=np.empty((B,T))
    source=np.zeros((1,B));messages=[];iid=np.log(np.asarray(q)/sum(q))
    for t,e in enumerate(edges[:T]):
        if smooth:messages.append(source)
        joint=source[e.source]+e.weight[:,None]
        prev=collect(joint,e.label,K).T
        past[:,t]=normalize(prev)
        now=past[:,t]+x[:,t]
        posterior[:,t]=normalize(now)
        inc[:,t]=logsumexp(now,axis=1)-logsumexp(x[:,t]+iid,axis=1)
        changed=collect(joint+x[:,t].T[e.label],e.target,e.m)
        source=normalize(changed.T).T
    out=dict(prefix=posterior,past=past,increment=inc)
    if smooth:
        back=np.zeros_like(source)
        offline=np.empty_like(x)
        for t in reversed(range(T)):
            e=edges[t];local=back[e.target]+e.weight[:,None]+x[:,t].T[e.label]
            offline[:,t]=normalize(collect(local+messages[t][e.source],e.label,K).T)
            back=normalize(collect(local,e.source,e.n).T).T
        out['offline']=offline
    return out

def apply(scores,quota,offset=0,*,smooth=False):
    """Concatenate groups and a possible partial final group. No drop or wrap."""
    s=np.asarray(scores,float);n=sum(quota)
    if s.ndim!=2 or s.shape[1]!=len(quota) or not 0<=offset<min(n,len(s)) or not np.isfinite(s).all():raise ValueError
    B,T=divmod(len(s)-offset,n);k=len(quota)
    parts=[]
    if offset:
        iid=np.log(np.asarray(quota)/n);past=np.broadcast_to(iid,(offset,k))
        u=normalize(s[:offset]+iid)
        parts.append(dict(prefix=u,past=past,increment=np.zeros(offset)))
        if smooth:parts[0]['offline']=u.copy()
    for a in (s[offset:offset+B*n].reshape(B,n,k),s[-T:][None] if T else None):
        if a is None or not len(a):continue
        r=infer(a,quota,smooth=smooth)
        parts.append({k:v.reshape((-1,)+v.shape[2:]) for k,v in r.items()})
    return {k:np.concatenate([r[k] for r in parts]) for k in parts[0]}

def greedy(scores,quota):
    """Decisions-only reference. Exact ties choose the lowest class."""
    z=np.zeros_like(scores,float)
    for i,row in enumerate(scores):
        if i%sum(quota)==0:remain=np.array(quota).copy()
        j=np.argmax(np.where(remain>0,row,-np.inf))
        z[i,j]=1;remain[j]-=1
    return z

def compare(s,quota):
    """Uniform priors across classes, all quotas equal."""
    if len(set(quota))!=1:raise ValueError
    r=apply(s,quota,smooth=True)
    wrong=apply(s,quota,offset=1)['prefix']
    logp={k:r[k] for k in ['prefix','past','offline']}
    logp.update(shifted=wrong,unary=normalize(s))
    np.testing.assert_allclose(logp['prefix'][::sum(quota)],logp['unary'][::sum(quota)],rtol=1.e-10,atol=1.e-10)
    for v in logp.values():np.testing.assert_allclose(np.exp(v).sum(1),1.,atol=1.e-10)
    return logp,greedy(s,quota)

def outcomes(y,logp,actions=None):
    y=np.asarray(y,int);rows=np.arange(len(y))
    if logp is None:
        return dict(accuracy=100*actions[rows,y],log_score=np.full(len(y),np.nan),brier=np.full(len(y),np.nan))
    if y.shape!=(len(logp),) or min(y)<0 or max(y)>=logp.shape[1]:raise ValueError
    p=np.exp(logp);v=winners(logp)[rows,y]
    return dict(accuracy=100*v,log_score=logp[rows,y],brier=((p-np.eye(p.shape[1])[y])**2).sum(1))
