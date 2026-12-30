"""Expected score exposure for equally stratified random event folds.

Define one command as R repetitions. Each repetition has n slots with
exactly k positive roles. All repetitions in the session are complete.
All folds have the same number of positives and negatives. Assignment
among positives and among negatives is uniform, independently. For a pair
conditioned to be in the same test fold, retain one positive in repetition A
and one negative in B. In the two repetitions let the remaining held label
counts be A:(a,b), B:(c,d) in (positive,negative) order. The held rate for A
is higher iff (1+a)(1+d) > b*c. A fixed EEG error can be repaired when
b=0 or c=0. Neither event can occur if the pair shares one repetition.
An arbitrary held positive-negative pair in a full session is in one
repetition with probability 1/(R*commands). For within-command pairs this
probability is 1/R. Equal class-stratified fold sizes give a nonrandom
denominator for the mean of fold AUCs over the entire session. Within-command
ratios involving random denominators are interpreted as pooled pair laws.
"""
from fractions import Fraction
from functools import lru_cache
from math import comb,prod


def falling(n,r):
    return prod(range(n-r+1,n+1))if n>=r else 0


def picks(N,h,u,v):
    """Probability of held counts in two disjoint slots of one class."""
    if not 0<=h<=N or min(u,v)<0 or u+v>N:raise ValueError('Bad sample counts')
    z=falling(N,u+v)
    w=[]
    for i in range(u+1):
        for j in range(v+1):
            q=comb(u,i)*comb(v,j)*falling(h,i+j)*falling(N-h,u+v-i-j)
            if q:w.append((i,j,q))
    assert sum(k for i,j,k in w)==z
    return w,z


@lru_cache(None)
def exact(n,k,repeats,commands,folds=5):
    if any(type(j)!=int or j<1 for j in (n,k,repeats,commands,folds))or not (
        0<k<n<=64 and repeats*commands>=2 and folds>=2):
        raise ValueError('Require positive counts, at least two folds and two cycles, 0 < k < n <= 64')
    cycles=repeats*commands
    P=cycles*k
    N=cycles*(n-k)
    p,r=divmod(P,folds)
    q,s=divmod(N,folds)
    if r or s or not min(p,q):raise ValueError('Each class count must be a multiple of folds')
    pos,dp=picks(P-1,p-1,k-1,k)
    neg,dn=picks(N-1,q-1,n-k,n-k-1)
    correct=force=0
    for a,c,w in pos:
        for b,d,v in neg:
            t=(1+a)*(1+d)-b*c
            correct+=w*v*(2*int(t>0)+int(t==0))
            force+=w*v*int(c==0 or b==0)
    def none(pop,test,special):return Fraction(falling(pop-test,special),falling(pop,special))
    no_b=none(N-1,q-1,n-k)
    no_c=none(P-1,p-1,k)
    delta=Fraction(force,dp*dn)
    assert delta==no_b+no_c-no_b*no_c
    between=Fraction(correct,2*dp*dn)
    plus=none(N,q,n-k)
    minus=none(P,p,k)
    def mix(C):return float((Fraction(1,2)+(C-1)*between)/C)
    return dict(n=n,k=k,repeats=repeats,commands=commands,folds=folds,
      positives=P,negatives=N,held_pairs=p*q*folds,positive_force=float(plus),negative_force=float(minus),
      fraction_forced=float((k*plus+(n-k)*minus)/n),cross_loss_fraction=float(delta),
      between_auc=float(between),within_auc=.5,command_auc=mix(repeats),session_auc=mix(cycles),
      session_force_only_auc=float(Fraction(1,2)+delta*Fraction(cycles-1,2*cycles)))
