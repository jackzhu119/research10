"""S356. Completion probabilities in an alternating-set transition schedule.

The author-linked source archived at the Git tree pinned below creates
a starting display (plus1 mode for test blocks), then draws outgoing
transition types with starting inventory (r,r) at each of four states
(2*C+set). C=1 denotes congruent. Set alternates. It calls an integer
draw with upper endpoint total-1, exclusive. With both counts positive
this gives probability a/(a+b-1) of I, (b-1)/(a+b-1) of C. Hence its
outgoing lists are independent, uniformly shuffled after reserving one
last C exit. The single-choice branch respects this law. The specific
bit within each destination is drawn separately without replacement
from an initially balanced deck (r,r); first bit is drawn separately.

For a connected balanced directed graph, reserve one successor of
every vertex. Permute each remaining outgoing list uniformly. Following
the lists starting from R uses the entire graph iff all the reserved
successors OUTSIDE R point eventually to R (last-exit argument in
cycle_entropy.py). Equivalently the functional graph has a unique
cycle and R lies on it. Thus for fixed reserves the accepted law of R
is just the proposal restricted to that cycle. The other lists require
NO further conditioning. For independent stochastic reserves and given
R, weight each directed tree to R by the product of its nonroot reserve
probabilities. Its sum is a directed Laplacian minor. The reserve at R
is independent. Condition them first, then shuffle all unreserved arcs.
Without first checking the conditioning, inventory draws generally do
not have their proposed transition probabilities after rejection.

Here all last exits go to C in the opposite set, giving a 2-cycle
of the C states. Under ideal RNG and restarting after a failed walk,
exactly half of proposals survive, both possible C roots equiprobable.
A finite independent retry cap affects the chance of obtaining a block,
not the conditional law of a completed one. The uniform complete-tour
comparison reserves each outgoing label with probability proportional
to multiplicity. Given an admissible start only one eighth of those
complete tours have all four last exits C (1/16 before conditioning on
the initial congruency). This is a 3-bit per-block gap, not an effect
size in EEG or behavior. The code version is not independently attested
as deployed. These are testable implications of a proposed law.
"""
from itertools import product
from math import comb
from functools import lru_cache
import hashlib,json
import numpy as np
from cycle_entropy import trails,law
from measure_source import BASE
TREE='61c6cf01e64c64c473691029793bfef0a48c6114'
def verify_code():
    d=BASE/'research/osf_sources'
    info=json.loads((d/'weiss.dat').read_bytes())
    assert info['sha']==TREE and not info.get('truncated',False)
    for k in ['config','misc','core']:
        p=k+'.js';f=d/p
        obj,=[z for z in info['tree']if z['path']=='archive/src/'+p]
        b=f.read_bytes()
        assert len(b)==obj['size']and hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==obj['sha']
    assert 'Math.random() * (max - min)'in (d/'misc.js').read_text()
    assert 'Ns[availableOptions[0]] + Ns[availableOptions[1]] - 1'in (d/'config.js').read_text()
def root_ok(successors,root):
    # Here every vertex has an outgoing edge.
    for s in range(len(successors)):
        for j in range(len(successors)):
            if s==root:break
            s=successors[s]
        else:return False
    return True
def table(r):
    x=np.zeros((4,4),int)
    for j in range(4):x[j,1-j%2::2]=r
    return x
def physical(a):
    """State and within-set bit at each chronological display."""
    a=np.asarray(a)
    assert a.ndim==2 and a.dtype.kind in 'iu' and a.min()>=0 and a.max()<16
    assert (a.shape[1]-1)%8==0
    state=a//2%4;bit=a%2
    assert np.all(a[:,1:]//8==state[:,:-1]//2)
    assert np.all((state[:,1:]+state[:,:-1])%2==1)
    return state,bit
def inventory(a):
    """Before each transition j -> j+1; does not debit the first display."""
    state,bit=physical(a)
    m,n=state.shape
    z=2*state[:,:-1]+state[:,1:]//2
    v=2*state[:,1:]+bit[:,1:]
    def calc(x):
        r=(n-1)//8
        T=np.eye(8,dtype=np.int16)[x]
        used=T.cumsum(1,dtype=np.int16)
        assert (used[:,-1]==r).all()
        return (r-used+T).reshape(m,n-1,4,2)
    return state,bit,calc(z),calc(v)
def last_prob(x):
    """P(C) under fixed final C for every active state's outgoing list."""
    a,b=np.moveaxis(x,-1,0)
    if np.any((a>0)&(b==0)):raise ValueError('incompatible reserve')
    return np.divide(b-1,a+b-1,out=np.where(b>0,1.,0.),where=a+b>1)
def at(x,u):
    return np.take_along_axis(x,u[...,None],axis=-1)[...,0]
def local_prob(x):
    z=x.sum(-1)
    return np.divide(x[...,1],z,out=np.zeros(z.shape,float),where=z>0)
@lru_cache(None)
def patterns():
    # Each row chooses an opposite-phase successor. For a given root
    # retain exactly the successor maps completing the traversal.
    v=np.array(list(product(range(2),repeat=4)))
    s=2*v+1-np.arange(4)%2
    valid=np.array([[root_ok(y,j)for y in s]for j in range(4)])
    assert np.all(valid.sum(1)==8)
    return v,valid
def conditioned(x,u,roots):
    """Uniform Euler P(C) at the next step given the actual prefix.

    Use the tree law on the remaining graph. A spent vertex has no
    residual inward edge unless it is the terminal root. Fictitious
    positive outgoing weights on spent vertices yield the same posterior
    on active vertices, as the factor for attaching those vertices to
    the active tree is independent of the active last exits.
    """
    v,good=patterns()
    x=np.asarray(x);u=np.asarray(u);root=np.broadcast_to(roots,u.shape)
    a=np.where(x.sum(-1,keepdims=True)==0,1,x)
    p=np.ones(u.shape+(len(v),))
    for j in range(4):p*=a[...,j,:][...,v[:,j]]
    p*=good[root]
    assert np.all(p.sum(-1)>0)
    ell=(p*v.T[u]).sum(-1)/p.sum(-1)
    n=at(x.sum(-1),u);c=at(x[...,1],u)
    assert np.all(n>=1)
    p=np.divide(c-ell,n-1,out=c.astype(float),where=n>1)
    assert p.min()>=-1.e-12 and p.max()<=1.+1.e-12
    return p

def paths(a):
    state,bit,x,y=inventory(a)
    m,n=state.shape;u=state[:,:-1]
    assert np.array_equal(state[:,0],state[:,-1])
    assert (state[:,0]>=2).all()
    assert (x[...,1]>=1).sum(axis=(1,2)).min()>0
    end=at(x.sum(-1),u)==1
    c=state[:,1:]//2
    assert np.all(c[end]==1) and np.all(end.sum(1)==4)
    pred={'reserved':at(last_prob(x),u),'inventory':at(local_prob(x),u),
          'uniform':conditioned(x,u,state[:,0:1]),'half':np.full(c.shape,.5)}
    return c,pred,end
def logprob(c,p):
    q=np.where(c,p,1.-p)
    if q.min()<=0:raise ValueError('zero probability for observed branch')
    return np.log2(q)
