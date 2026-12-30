"""Design-only audit before fitting any P300 model.

One input unit is one whole round. Each block gets an explicit ID and a
positive number of rounds. Assume each round shows the same physical slots
in a block. Then all rounds in a split block have training matches, regardless
of the labels. That is an access count, not an estimate of an EEG model's AUC.

The exact constrained answer is a packing problem. Unexposed blocks are
wholly allocated to one fold so their total length is at most the maximum
mass packable into the supplied capacities. In an optimal packing no left-out
block fits any residual bin, or the solution would improve. Partition the
remaining rounds arbitrarily among residual capacities. They necessarily
split every left-out block, attaining that same bound. For common length R,
fill floor(h_j/R) blocks in every fold. All remainders are smaller than R and
their sum is a multiple of R. This minimizes exposure in every fold at once.

A second problem keeps every block intact and minimizes the maximum absolute
deviation from equal test sizes. It can require changing the requested sizes.
Higher-level groups and contacts between raw samples must be audited separately.
"""
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from numbers import Integral
import numpy as np


class BudgetExceeded(RuntimeError):
    """No certificate should be issued for this request."""


def sizes(x):
    v=tuple(x)
    if not v or any(isinstance(t,bool)or not isinstance(t,Integral)or t<=0 for t in v):
        raise ValueError('Need a nonempty list of positive integer sizes')
    return tuple(map(int,v))


def balanced(total,folds=5):
    n,f=sizes([total,folds])
    if not n>=f>=2:raise ValueError('Need at least as many rounds as folds')
    q,r=divmod(n,f)
    return tuple(q+int(j<r)for j in range(f))


def deviation(load):
    v=sizes(load);n=sum(v);f=len(v)
    return Fraction(max(abs(f*h-n)for h in v),f)


def stable_floor(repeats,capacity):
    """Per-fold minimum key overlap rate and minimum lookup AUROC.

    The AUROC statement additionally requires exactly k of n target slots
    per round, stable roles per key, and design prevalence for unseen keys.
    The only loss of concordance is a tie when both held keys are unseen.
    """
    r,h=sizes([repeats,capacity])
    loss=Fraction(h%r,h)
    return loss,1-(1-loss)**2/2


@dataclass(frozen=True)
class Assignment:
    counts:tuple
    folds:tuple

    @property
    def split(self):
        return tuple(i for i,v in enumerate(self.folds)if len(set(v))>1)

    @property
    def exposed(self):
        return sum(len(self.folds[i])for i in self.split)

    @property
    def gap(self):return deviation(self.counts)

    def verify(self,lengths):
        if len(self.folds)!=len(lengths)or tuple(len(b)for b in self.folds)!=tuple(lengths):
            raise ArithmeticError('Block size mismatch')
        c=[0]*len(self.counts)
        for b in self.folds:
            for v in b:
                if not 0<=v<len(c):raise ArithmeticError('Fold out of range')
                c[v]+=1
        if tuple(c)!=self.counts or min(c)<1:raise ArithmeticError('Fold count mismatch')
        return self


def ordered(v,seed):
    if not isinstance(seed,Integral)or isinstance(seed,bool)or seed<0:raise ValueError('Use a nonnegative seed')
    p=np.random.default_rng(seed).permutation(len(v))
    return sorted(map(int,p),key=lambda i:-v[i])


def fixed(lengths,capacities,seed=0,budget=400000):
    """Minimize exposed rounds. This diagnostic can require split blocks."""
    v=sizes(lengths);caps=sizes(capacities)
    if len(caps)<2 or sum(caps)!=sum(v):raise ValueError('Capacities must cover all rounds exactly')
    ids=ordered(v,seed);w=[v[i]for i in ids]
    n=len(w)
    room=list(caps)
    chosen=[None]*n
    spent=0

    def add(j,k):
        assert room[k]>=w[j]
        chosen[ids[j]]=(k,)*w[j]
        room[k]-=w[j]

    if w[0]==w[-1]:
        start=0
        for k,h in enumerate(caps):
            for _ in range(h//w[0]):
                add(start,k);start+=1
    else:
        if n>400:raise BudgetExceeded('More than 400 unequal lengths, use a separate integer solver')
        total=[0]*(n+1)
        for i in reversed(range(n)):total[i]=total[i+1]+w[i]

        @lru_cache(None)
        def pack(i,c):
            nonlocal spent
            spent+=1
            if spent>budget:raise BudgetExceeded('No exact fixed-size certificate within state budget')
            if i==n:return 0,-1
            if w[i]==w[-1]:
                k=next((j for j,b in enumerate(c)if b>=w[i]),-1)
                return w[i]*min(n-i,sum(b//w[i]for b in c)),k
            best=-1;tag=-1
            limit=min(total[i],sum(c))
            for j,b in enumerate(c):
                if b<w[i]or(j and c[j-1]==b):continue
                r=list(c);r[j]-=w[i]
                val=w[i]+pack(i+1,tuple(sorted(r)))[0]
                if val>best:best,tag=val,j
                if best==limit:break
            if best<min(total[i+1],sum(c)):
                val=pack(i+1,c)[0]
                if val>best:best,tag=val,-1
            return max(best,0),tag

        protected=pack(0,tuple(sorted(room)))[0]
        for i in range(n):
            c=tuple(sorted(room));_,j=pack(i,c)
            if j>=0:add(i,room.index(c[j]))
        pack.cache_clear()
        if sum(room)!=sum(v)-protected:raise ArithmeticError('Packing witness failed')
    residual=sum(room)
    if residual:
        rest=[i for i in ids if chosen[i]is None]
        if not rest or min(v[i]for i in rest)<=max(room):raise ArithmeticError('Packing can be improved')
        pool=iter(j for j,k in enumerate(room)for _ in range(k))
        for i in rest:chosen[i]=tuple(next(pool)for _ in range(v[i]))
    out=Assignment(caps,tuple(chosen)).verify(v)
    if out.exposed!=residual:raise ArithmeticError('Split count mismatch')
    return out


def intact(lengths,folds=5,seed=0,budget=400000):
    """Keep whole blocks. Return an exact minimax fold assignment.

    The feasibility predicate under a maximum spread bound D is monotone.
    Search all nonequivalent placements by sorted integer loads, with lower
    and upper capacity pruning. Binary search is over exact integer D in
    units of 1/folds. State limits fail explicitly without a best-effort tag.
    """
    v=sizes(lengths);f=sizes([folds])[0]
    n=len(v);H=sum(v)
    if not n>=f>=2:raise ValueError('Too few independent blocks')
    ids=ordered(v,seed);w=[v[i]for i in ids]
    def issue(labels):
        z=[None]*n
        loads=[0]*f
        for i,j in zip(ids,labels):
            z[i]=(j,)*v[i];loads[j]+=v[i]
        return Assignment(tuple(loads),tuple(z)).verify(v)
    # Feasible upper bound, longest block to lightest fold.
    loads=[0]*f;labels=[]
    for i in ids:
        j=loads.index(min(loads));labels.append(j);loads[j]+=v[i]
    best=issue(labels)
    lower=int(deviation(balanced(H,f))*f)
    high=int(best.gap*f)
    if high==lower or w[0]==w[-1]:return best
    if n>400:raise BudgetExceeded('More than 400 unequal lengths, use a separate integer solver')
    remaining=[0]*(n+1)
    for i in reversed(range(n)):remaining[i]=remaining[i+1]+w[i]
    spent=0

    def attempt(distance):
        L=max(1,(H-distance+f-1)//f)
        U=(H+distance)//f
        if U<L or w[0]>U:return None

        @lru_cache(None)
        def place(i,levels):
            nonlocal spent
            spent+=1
            if spent>budget:raise BudgetExceeded('No exact no-split certificate within state budget')
            if i==n:return -2 if min(levels)>=L else -1
            if sum(max(0,L-t)for t in levels)>remaining[i]:return -1
            if sum(t<L for t in levels)>n-i:return -1
            for j,a in enumerate(levels):
                if w[i]+a>U:break
                if j and a==levels[j-1]:continue
                b=list(levels);b[j]+=w[i]
                if place(i+1,tuple(sorted(b)))!=-1:return j
            return -1
        loads=[0]*f;labels=[]
        for i in range(n):
            lv=tuple(sorted(loads))
            k=place(i,lv)
            if k==-1:
                place.cache_clear()
                return None
            j=loads.index(lv[k]);labels.append(j);loads[j]+=w[i]
        place.cache_clear()
        u=issue(labels)
        if u.gap*f>distance:raise ArithmeticError('Invalid minimax certificate')
        return u

    while lower<high:
        d=(lower+high)//2
        a=attempt(d)
        if a is None:lower=d+1
        else:best=a;high=int(a.gap*f)
    if lower!=best.gap*f:raise ArithmeticError('Objective and witness disagree')
    return best


def assign(blocks,plan):
    """Map one row per round back to its original input order."""
    x=np.asarray(blocks)
    if x.ndim!=1 or x.dtype.kind not in 'iuU'or not len(x):raise ValueError('Need a block ID per round')
    _,u,n=np.unique(x,return_inverse=True,return_counts=True)
    plan.verify(n)
    result=np.empty(len(u),int)
    result[np.argsort(u,kind='stable')]=np.concatenate(plan.folds)
    return result
