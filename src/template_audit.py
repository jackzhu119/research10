"""S183. Fixed full-day template replay and audit of randomization assumptions.

For strictly causal forecasts d_t and actual law v_t given the revealed
past, the conditional score is log(d_t(y_t)/<v_t,d_t>). Regardless of how
the d_t are produced, its path sum is bounded by -log P(y_1:T).
In particular a deterministic step contributes exactly zero. If an entire
experiment is a draw from a small template library and the chosen path
retains positive prior mass, the whole-day bound is the surprisal of
that path under the library. This is not a bound under an arbitrary
distribution with merely the same single-trial marginals.
"""
import numpy as np
from scipy.special import logsumexp
from quota import infer,normalize
from joint_risk import audit_counts

def pack(y,mode):
    s,c=np.unique(y,return_counts=True,axis=0)
    if mode=='unique':c=np.ones(len(s))
    elif mode!='empirical':raise ValueError
    return s,c/c.sum()

def design(bank,w,k):
    bank=np.asarray(bank);w=np.asarray(w,float)
    if (bank.ndim!=2 or not np.issubdtype(bank.dtype,np.integer) or
        len(bank)!=len(w) or w.ndim!=1 or min(w)<=0 or not np.isclose(w.sum(),1) or
        bank.min()<0 or bank.max()>=k):raise ValueError('Illegal design')
    return np.eye(k)[bank],np.log(w)

def template(bank,w,x):
    """log probability outputs admit -inf where structural zeros are specified."""
    x=np.asarray(x,float)
    if x.ndim!=2 or not np.isfinite(x).all() or not 1<=len(x)<=bank.shape[1]:raise ValueError
    phi,lw=design(bank[:,:len(x)],w,x.shape[1])
    rows=(phi*x).sum(2).T
    ending=lw+np.cumsum(rows,axis=0)
    start=np.vstack([lw,ending[:-1]])
    def predict(z):
        return logsumexp(normalize(z).T[:,:,None],b=phi,axis=0)
    return dict(slot=predict(np.broadcast_to(lw,start.shape)),past=predict(start),
                now=predict(ending)),logsumexp(ending,axis=1)

def process(x,n,bank,w):
    """Sequential mixture of two fixed generative laws, with prior odds one."""
    K=len(n);N=sum(n)
    blocks=[infer(x[j:j+N][None],n) for j in range(0,len(x),N)]
    q=np.vstack([f['prefix'][0] for f in blocks]);u=normalize(x)
    out,cap=template(bank,w,x)
    evidence=np.concatenate([f['increment'][0] for f in blocks])+logsumexp(x+np.log(np.asarray(n)/N),axis=1)
    base=np.cumsum(evidence)
    mix=normalize(np.logaddexp(cap[:,None]+out['now'],base[:,None]+q))
    return dict(unary=u,quota=q,mixture=mix,**out)

def library_history(bank,w,y,k):
    """Ground-truth history used for audit only. No smoothing of an incompatible path."""
    phi,lw=design(bank,w,k)
    if bank.shape[1]!=len(y):raise ValueError('Length')
    v=[];p=np.exp(lw)
    for j,a in enumerate(y):
        v.append(p@phi[:,j]/p.sum())
        p*=bank[:,j]==a
        if not p.sum():return None,j+1
    return np.array(v),None

def evaluate(s,y,v):
    i=np.arange(len(y));c=s[i,y]
    if not np.isfinite(c).all() or (v[i,y]<=0).any():raise ValueError('Unsupported label')
    np.testing.assert_allclose(logsumexp(s,axis=1),0.,atol=1.e-9)
    h=-np.log(v[i,y])
    fresh=c-logsumexp(s,b=v,axis=1)
    if (fresh>h+1.e-9).any():raise ArithmeticError('Law-specific bound failed')
    deterministic=(v>0).sum(1)==1
    np.testing.assert_allclose(fresh[deterministic],0.,atol=1.e-9)
    hit=s==s.max(1,keepdims=True)
    return dict(accuracy=hit[i,y]/hit.sum(1),total=c+np.log(s.shape[1]),conditional=fresh,
                upper=h,forced=deterministic)
