"""S285. Evidence for a named sensor sequence with unknown block effects.

Freeze pairs of sequences (a_d, y_d) before seeing a query. The two alphabets
can differ. For score matrix X in one group, template d receives the factor
 F_d(X) = exp <X, a_d> / mean_pi exp <pi X, a_d>
where the bracket sums the selected scores. Hence:

* Any per-observation offset or per-class offset constant across this group
  cancels exactly, with no requirement that the counts match across donors.
  In particular this covers arbitrary groupwise class-intercept drift on
  log scores. A position x class interaction need not cancel. No correction
  for a time-varying gain, serial dependence or a clock is implied.
* Conditional on past groups and current bag of score rows, each factor has
  mean 1 under uniform reordering, including ties. Symmetry of underlying
  features followed by common coordinate offsets and arbitrary row offsets
  also suffices. The neutral mass and the individual wealths form a martingale
  on GROUP BOUNDARIES under the first condition. No stopping inside groups.
* For D equally weighted donors the total wealth is at least 1/2 and at least
  the wealth of the best single donor divided by 2D, path by path. This
  guarantee can never be transferred verbatim to log scores on target labels.
  In particular one can change every y_d and preserve every order score.
* If the observation law for a fixed named template is independent emissions
  with log densities X[i,k] plus arbitrary row and group-class terms,
  F_d is its conditional order likelihood ratio versus uniform. This holds
  even if the unordered bag is informative for the donor. Conditioning
  separately then mixing is NOT the full posterior unless bags are
  uninformative given previous groups. Rather it defines a model that
  discards donor information in those bags. No emission assumption is
  needed for validity under the order null.
"""
from itertools import permutations
from functools import lru_cache
import numpy as np
from scipy.special import logsumexp

@lru_cache(maxsize=6)
def permutations_of(n):
    if not 1<=n<=6:raise ValueError('group width must be 1 to 6')
    return np.array(list(permutations(range(n))))

def factor(x,donors):
    """Return log order factor and a separate iid-reference comparator."""
    x=np.asarray(x,float);a=np.asarray(donors)
    if x.ndim!=2 or a.ndim!=2 or a.shape[1]!=len(x) or not np.isfinite(x).all():
        raise ValueError('score/donor shape or value')
    if a.dtype.kind not in 'iu' or not a.size or a.min()<0 or a.max()>=x.shape[1]:
        raise ValueError('invalid donor')
    # Double centering is not necessary for order factors. It limits
    # loss of precision under large additive offsets.
    z=x-x.mean(1,keepdims=True)
    independent=z[np.arange(len(x)),a].sum(1)-(logsumexp(z,axis=1)-np.log(x.shape[1])).sum()
    z-=z.mean(0,keepdims=True)
    order=permutations_of(len(x))
    s=z[order[:,None,:],a[None]].sum(2)
    return s[0]-logsumexp(s,axis=0)+np.log(len(order)),independent

def run(x,heard,targets,k,width=4):
    """Three log prediction streams (conditional, iid-reference, initial).
    The log-wealth array has one more row than the number of groups.
    """
    x=np.asarray(x,float);heard=np.asarray(heard);targets=np.asarray(targets)
    if (targets.ndim!=2 or targets.dtype.kind not in 'iu' or heard.shape!=targets.shape or
        min(targets.shape)<1 or targets.shape[1]!=len(x) or k<2 or targets.min()<0 or targets.max()>=k):
        raise ValueError('target shape or value')
    if not 1<=width<=6:raise ValueError('width')
    n=len(heard)
    prior=np.r_[-np.log(2.),np.full(n,-np.log(2*n))]
    state=np.broadcast_to(prior,(3,n+1)).copy()
    pred=np.empty((3,len(x),k));wealth=[np.zeros(3)]
    for start in range(0,len(x),width):
        sl=slice(start,start+width);y=targets[:,sl]
        # An independent uniform target contributes 1/k for every position.
        # Keep log-domain sums so an arbitrarily small neutral weight survives.
        z=state-wealth[-1][:,None]
        for c in range(k):
            vals=logsumexp(z[:,1:,None],b=(y==c)[None],axis=1)
            pred[:,sl,c]=np.logaddexp(z[:,:1]-np.log(k),vals)
        state[:2,1:]+=np.stack(factor(x[sl],heard[:,sl]))
        wealth.append(logsumexp(state,axis=1))
    if np.max(np.abs(logsumexp(pred,axis=2)))>1.e-8:raise ArithmeticError('normalization')
    return np.stack(wealth),pred

def evaluate(pred,y):
    """Return exact-tie randomized accuracy and bits/event above uniform."""
    best=pred>=pred.max(2,keepdims=True)-1.e-12
    i=np.arange(len(y))
    return (best/best.sum(2,keepdims=True))[:,i,y],(pred[:,i,y]+np.log(pred.shape[-1]))/np.log(2)
