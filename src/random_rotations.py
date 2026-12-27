"""Random rotation expectation of a simultaneous multichoice contact audit.

Each rotation is a completely new random permutation of all D*m codes. Each
option's held occurrence is selected independently and uniformly among K
repetitions. The score is one iff there is no contact with a training
positive. There are D positive options and N=D*(m-1) rivals. Cartesian
winner sets use fractional ties. Only the undirected overlap graph, the
rotation size and the code dimensions enter this calculation.

First assign each held positive a rotation, then place the remaining
training positives uniformly without replacement inside each rotation.
Given these locations, in a rotation with c held positives, A unexposed
sites among the N+c remaining sites imply q ~ Hypergeom(N+c,A,c) safe
held positives. The remaining A-q safe sites are allocated uniformly to
the N rivals. For l specified rivals to be simultaneously safe, split
them among the rotations: j assigned to this rotation contributes

      C(A-q,j) / [C(N,j) j!].

Multiply the generating polynomials over rotations, multiply the coefficient
of degree l by l!/K^l, and retain the total number Q of safe held positives
as a second index. This gives the joint all-safe moments for exchangeable
rivals. Binomial inversion recovers the number R of safe rival selections.
Conditional on Q,R the R safe rivals are uniformly distributed across the
D axes. No independence between competing held scores is assumed.

When only consecutive rotations can overlap, the safe-site count in the
current rotation depends on three training-positive placements. The dynamic
program retains only the exposure mask left by the preceding rotation and
the exact current training placement. A boundary mask is just a bitset.
This reduces repeated computations for large alphabets. No decision scores,
event roles, empirical permutation or random draws are used in this file.
"""
from functools import lru_cache
from itertools import combinations,combinations_with_replacement
from math import comb,factorial,prod
import numpy as np


def _check(d,m,g):
    if not isinstance(d,(int,np.integer)) or d not in (1,2) or not isinstance(m,(int,np.integer))or not 2<=m:
        raise ValueError('one or two axes, at least two choices on each')
    a=np.asarray(g);b=int(d*m)
    if a.ndim!=2 or not len(a) or a.dtype!=bool or a.shape[0]!=a.shape[1] or len(a)%b:
        raise ValueError('complete rotations, boolean graph')
    if b>16:raise ValueError('bitset implementation supports at most 16 sites per rotation')
    if np.any(a!=a.T)or np.any(a.diagonal()):raise ValueError('graph must be symmetric without loops')
    i,j=np.nonzero(a)
    if np.any(np.abs(i//b-j//b)>1):raise ValueError('link across nonadjacent rotations')
    return a


@lru_cache(None)
def _bits(size):
    return np.array([i.bit_count()for i in range(1<<size)],int)


@lru_cache(None)
def _subsets(b,size):
    return np.asarray(list(combinations(range(b),size)),int)


def _project(graph,sites):
    """For each possible training placement, encode its covered sites."""
    z=graph[sites].any(axis=1)
    return z.astype(int)@(1<<np.arange(graph.shape[1]))


@lru_cache(None)
def _kernel(d,n,c):
    """Truncated polynomial multiplication by a local safe-count factor."""
    L=(d+1)*(n+1)
    op=np.zeros((n+c+1,d+1,n+1,d+1,n+1))
    for a in range(n+c+1):
        for q in range(c+1):
            if q>a or c-q>n+c-a:continue
            mass=comb(a,q)*comb(n+c-a,c-q)/comb(n+c,c)
            for j in range(a-q+1):
                gain=mass*comb(a-q,j)/(comb(n,j)*factorial(j))
                v,t=np.indices((d+1-q,n+1-j))
                op[a,v,t,v+q,t+j]+=gain
    return op.reshape(-1,L)


def _step(blocks,r,b,d,left,c,right):
    """Return indices that group polynomial contributions by sufficient masks."""
    n=b-d
    here=_subsets(b,d-c)
    before=_subsets(b,d-left)
    after=_subsets(b,d-right)
    k=len(blocks)
    own=_project(blocks[r,:,r,:]|np.eye(b,dtype=bool),here)
    prev=np.unique(_project(blocks[r-1,:,r,:],before))if r else np.zeros(1,int)
    if r+1<k:
        nxt,j=np.unique(_project(blocks[r+1,:,r,:],after),return_inverse=True)
        send,h=np.unique(_project(blocks[r,:,r+1,:],here),return_inverse=True)
        h=h.ravel();j=j.ravel()
    else:
        nxt=np.zeros(1,int);j=np.zeros(1,int)
        send=np.zeros(1,int);h=np.zeros(len(here),int)
    unavailable=prev[:,None]|own[None,:]
    a=b-_bits(b)[nxt[:,None,None]|unavailable]
    if (a>n+c).any():raise ArithmeticError('training support')
    count=len(send)
    R=len(nxt)*count
    bins=(np.arange(len(nxt))[:,None,None]*count+h[None,None,:])*(n+c+1)+a
    return bins.reshape(len(nxt),-1),R,count,j


def _advance(state,step,op):
    """Sum previous assignments, update moments, and average new placements."""
    idx,rows,count,j=step
    L=op.shape[1]
    if idx.shape[1]!=state.size//L:raise ArithmeticError('boundary state')
    where=idx[:,:,None]*L+np.arange(L)
    values=np.broadcast_to(state.reshape(1,-1,L),where.shape)
    grouped=np.bincount(where.ravel(),weights=values.ravel(),minlength=rows*op.shape[0])
    new=(grouped.reshape(rows,-1)@op).reshape(-1,count,L)
    return new[j].transpose(1,0,2)/len(j)


def _moments(d,m,g):
    b=m*d;k=len(g)//b;n=b-d;L=(d+1)*(n+1)
    blocks=g.reshape(k,b,k,b)
    out=np.zeros((d+1,n+1))
    cached={}
    for chosen in combinations_with_replacement(range(k),d):
        c=np.bincount(chosen,minlength=k)
        multiplicity=factorial(d)//prod(factorial(int(i))for i in c)
        initial=comb(b,d-int(c[0]))
        state=np.zeros((1,initial,L));state[:,:,0]=1./initial
        for r in range(k):
            key=(r,int(c[r-1])if r else d,int(c[r]),int(c[r+1])if r+1<k else d)
            if key not in cached:cached[key]=_step(blocks,r,b,d,*key[1:])
            state=_advance(state,cached[key],_kernel(d,n,int(c[r])))
        out+=state.reshape(d+1,n+1)*(multiplicity/k**d)
    return out*np.array([factorial(l)/k**l for l in range(n+1)])


def _credit(d,m,q,r):
    def one(safe,count):
        if safe:return 1/(1+count)
        return (count==0)/m
    if d==1:return one(q,r)
    total=0.
    for h in range(max(0,r-m+1),min(m-1,r)+1):
        mass=comb(m-1,h)*comb(m-1,r-h)/comb(2*(m-1),r)
        # For one safe positive, both axis orderings give the same answer.
        total+=mass*one(q>=1,h)*one(q==2,r-h)
    return total


def distribution(axes,options,graph):
    """Joint law of Q safe positives and R safe rivals, including all ties."""
    g=_check(axes,options,graph)
    d,m=int(axes),int(options);n=d*(m-1)
    moment=_moments(d,m,g)
    inv=np.array([[(-1)**(l-r)*comb(n,r)*comb(n-r,l-r)if l>=r else 0
                   for r in range(n+1)]for l in range(n+1)])
    prob=moment@inv
    if np.min(prob)<-1.e-9 or abs(prob.sum()-1)>1.e-9:raise ArithmeticError('inversion error')
    # Recover the all-safe moments as a numerical audit, including mass.
    back=np.array([[comb(r,l)/comb(n,l)for l in range(n+1)]for r in range(n+1)])
    np.testing.assert_allclose(prob@back,moment,atol=2.e-10,rtol=1.e-10)
    return prob


def predict(axes,options,graph):
    """Fractional full choice rate and both positive and rival contact rates."""
    z=distribution(axes,options,graph)
    q,r=np.indices(z.shape)
    n=axes*(options-1)
    gain=np.array([[_credit(axes,options,i,j)for j in range(n+1)]for i in range(axes+1)])
    return dict(rate=float((z*gain).sum()),pos=float(1-(q*z).sum()/axes),
                neg=float(1-(r*z).sum()/n),chance=1/options**axes)
