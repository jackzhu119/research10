"""S275. Exact terminal-preserving order evidence for a fixed latent multiset.

Prior result: applying a Doob martingale on each orbit, then taking a
lower bound, is from Koning (2310.01153v5, section 5.3, Example 8).
See also Ramdas et al. (2009.03167v3, section 7). Here a count
reduction avoids considering all observation bags, even for real scores.

Let m be the counts of latent labels, n=sum(m). Let P be ANY fixed
distribution on strings a of these counts, Q uniform on the same strings.
For positive vectors x_i assign L_P(x)=E_P product_i x_i[a_i].
The terminal statistic T=L_P/L_Q has mean 1 on every permutation orbit
of the x_i: the denominator is invariant and equals the orbit mean of
the numerator. No correctness of P or normalization of scores is needed.

At prefix x of length t, partition the weighted P mass by remaining counts:
    A(c) = E_P[1{remaining=c} product_{i<=t} x_i[a_i]]
and similarly D(c) for Q. Conditional on the prefix in an orbit completed
by an unordered suffix z, the mean terminal statistic is exactly
    sum_c A(c) H_c(z) / sum_c D(c) H_c(z),
where H_c(z) averages the suffix product for a uniformly ordered string
of counts c. Indeed, averaging over suffix permutations only needs c,
and the full denominator is constant. The infimum over z is safe at
every stopping time under exchangeability of the score vectors. It is
also pointwise largest among e-processes with this terminal payoff:
stop at a specified prefix whenever reached, otherwise at n. Under
EACH compatible orbit that prefix has positive mass and the mean at n
is exactly 1. Increasing the prefix above the conditional terminal mean
would violate this stopping rule. No optimality over terminal payoffs.

For arbitrary positive vectors the infimum is min_c A(c)/D(c):
a weighted average cannot be smaller, and for any minimizing c choose
suffix vectors tending to the basis vectors with exactly these counts.
For vectors in the cone of finitely many positive rays, each suffix
expands by multilinearity to a nonnegative combination of ray tuples.
The ratio is minimized at a tuple of rays. It suffices to enumerate
their HISTOGRAM u, evaluating the coefficients
    [v^u] product_k (sum_j ray[k,j] v_j)^c_k .
These coefficients equal H_c times the number of suffix permutations,
which cancels. Thus narrowing the alphabet can only improve the envelope.
The null is exchangeability CONDITIONAL on any information used to fix
the prior, and stopping uses only this past and the revealed vectors.
Fresh labels alone do not imply it. Dependence, drift or time-varying
feature extraction may break it. The minimum is generally not itself a
supermartingale. Neither model selection nor causation follows from it.
"""
from functools import lru_cache
from itertools import product
from math import prod,comb
import numpy as np

def normalized(x):
    v=x.sum(-1,keepdims=True)
    if not np.isfinite(v).all() or (v<=0.).any():raise ArithmeticError('empty layer')
    return x/v

@lru_cache(maxsize=12)
def layers(m):
    """Remaining multiplicities and one-step transitions. T layer counts sum to n-t."""
    if not m or any(not isinstance(v,(int,np.integer)) or v<1 for v in m):raise ValueError
    if prod(v+1 for v in m)>1500000:raise ValueError('state space too large')
    n=sum(m);k=len(m)
    states=[[] for _ in range(n+1)]
    for c in product(*(range(v+1)for v in m)):states[n-sum(c)].append(c)
    r=[np.array(v,dtype=int)for v in states]
    edges=[]
    for t,h in enumerate(r[:-1]):
        other={a:i for i,a in enumerate(states[t+1])}
        v=[]
        for j in range(k):
            cur=np.flatnonzero(h[:,j])
            l=h[cur].copy();l[:,j]-=1
            nxt=np.fromiter((other[tuple(q)]for q in l),dtype=int,count=len(cur))
            v.append((cur,nxt))
        edges.append(v)
    return r,edges

@lru_cache(maxsize=128)
def bags(n,k):
    """Weak compositions in increasing first component."""
    if n==0:return ((0,)*k,)
    if k==1:return ((n,),)
    return tuple((i,)+z for i in range(n+1)for z in bags(n-i,k-1))

@lru_cache(maxsize=12)
def plan(m,k):
    """For each latent remainder, pop one deterministic token and convolve its row."""
    r,edges=layers(m)
    if sum(len(h)*comb(sum(m)-t+k-1,k-1)for t,h in enumerate(r))>6000000:
        raise ValueError('coefficient space too large')
    out=[]
    for t,h in enumerate(r[:-1]):
        n=sum(m)-t
        cols={a:i for i,a in enumerate(bags(n,k))}
        ix=np.empty((k,len(bags(n-1,k))),int)
        for i,z in enumerate(bags(n-1,k)):
            for j in range(k):ix[j,i]=cols[z[:j]+(z[j]+1,)+z[j+1:]]
        first=np.argmax(h>0,axis=1)
        rem=np.zeros(len(first),int)
        for j,(s,v) in enumerate(edges[t]):
            use=first[s]==j;rem[s[use]]=v[use]
        out.append((first,rem,ix,len(cols)))
    return out

def coefficients(m,rays):
    """A single dictionary of positive rays is fixed before the pass."""
    w=np.asarray(rays,float)
    if w.ndim!=2 or w.shape[0]!=len(m) or w.shape[1]<1 or not np.isfinite(w).all() or w.min()<=0:
        raise ValueError
    w=w/w.max(0)
    spec=plan(tuple(m),w.shape[-1])
    z=[None]*(len(spec)+1);z[-1]=np.ones((1,1))
    for t in range(len(spec)-1,-1,-1):
        first,rem,ix,size=spec[t]
        h=np.zeros((len(first),size))
        earlier=z[t+1][rem]
        for j,v in enumerate(ix):h[:,v]+=earlier*w[first,j,None]
        z[t]=h
        # Keep the polynomial scale intact across bags for the next convolution.
        if h.min()<=0 or not np.isfinite(h).all():raise ArithmeticError('ray conditioning')
    return [a/a.max(0,keepdims=True)for a in z]

class Law:
    """P(a) proportional to the product of pre-pass weights w[i,a_i]."""
    def __init__(self,m,w):
        self.r,self.edges=layers(tuple(m))
        a=np.asarray(w,float)
        if a.ndim!=3 or a.shape[1:]!=(sum(m),len(m)) or not len(a):raise ValueError
        if not np.isfinite(a).all() or a.min()<0 or a.max(-1).min()==0:raise ValueError
        self.w=a/a.max(-1,keepdims=True)
        n=len(a);self.b=[None]*len(self.r)
        self.b[-1]=np.ones((n,1))
        for t in range(len(self.r)-2,-1,-1):
            q=np.zeros((n,len(self.r[t])))
            for j,(cur,nxt)in enumerate(self.edges[t]):
                q[:,cur]+=self.b[t+1][:,nxt]*self.w[:,t,j,None]
            self.b[t]=normalized(q)
        self.f=self.b[0].copy()
        self.log=np.zeros(n)
        self.t=0
    def remaining(self):
        return normalized(self.b[self.t]*self.f)
    def predict(self):
        t=self.t
        if t>=len(self.edges):raise IndexError('pass complete')
        q=np.empty_like(self.w[:,t])
        for j,(cur,nxt)in enumerate(self.edges[t]):
            q[:,j]=(self.f[:,cur]*self.b[t+1][:,nxt]).sum(-1)*self.w[:,t,j]
        return normalized(q)
    def observe(self,x):
        t=self.t
        p=self.predict()
        if x.shape!=p.shape or x.min()<=0 or not np.isfinite(x).all():raise ValueError
        z=(x*p).sum(-1)
        g=np.zeros((len(x),len(self.r[t+1])))
        for j,(cur,nxt)in enumerate(self.edges[t]):
            g[:,nxt]+=self.f[:,cur]*(x[:,j]*self.w[:,t,j])[:,None]
        self.f=normalized(g);self.log+=np.log(z)
        self.t+=1
        return p

def ratios(a,b):
    if (b<=0).any() or (a<0).any() or not np.isfinite(a+b).all():raise ArithmeticError('conditioning')
    with np.errstate(divide='ignore'):
        return np.log(a)-np.log(b)

def monitor(m,w,x,*,rays=None):
    """Batch of independent passes. Return natural logs, including empty prefix.

    rays specifies the declared support cone. The caller must fix it before
    the pass and ensure every score belongs to it. No rays means all positive
    vectors. Changing an unseen score cannot change an earlier result.
    """
    w=np.asarray(w,float);x=np.asarray(x,float)
    if w.shape!=x.shape or x.ndim!=3:raise ValueError
    a=Law(m,w);b=Law(m,np.ones_like(w))
    h=None if rays is None else coefficients(m,rays)
    batch,n,k=w.shape
    raw=np.empty((batch,n+1));wide=raw.copy();idx=np.zeros_like(raw,dtype=int)
    finite=raw.copy()if h is not None else None
    p=np.empty_like(w);q=p.copy()
    for t in range(n+1):
        A=a.remaining();D=b.remaining()
        raw[:,t]=a.log-b.log
        v=ratios(A,D)
        wide[:,t]=raw[:,t]+v.min(-1)
        idx[:,t]=np.argmin(v,axis=-1)
        if h is not None:
            u=ratios(A@h[t],D@h[t])
            finite[:,t]=raw[:,t]+u.min(-1)
            if (finite[:,t]+1.e-10<wide[:,t]).any():raise ArithmeticError('domain mismatch')
        if t==n:break
        y=x[:,t,:]
        p[:,t]=a.observe(y);q[:,t]=b.observe(y)
    return dict(naive=raw,wide=wide,finite=finite,minimum=idx,p=p,q=q)

def categorical(m,w,v,rays):
    """Rows of rays are latent labels. Columns are observed vote categories."""
    v=np.asarray(v);a=np.asarray(rays,float)
    if v.ndim!=2 or not np.issubdtype(v.dtype,np.integer) or v.min()<0 or v.max()>=a.shape[-1]:
        raise ValueError
    return monitor(m,w,a.T[v],rays=a)
