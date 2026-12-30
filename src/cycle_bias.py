"""Protocol-only forecast of diagnostic exposure in random event CV.

An event is in the specified held fold with probability p, independently.
For two events already known to be evaluated together, all other events of
both cycles are still independent with probability p. When a held positive
is paired with a held negative in the same cycle, no count can force either.
In distinct cycles, an extreme quota can remove any baseline discordance.
Forcing both extreme bins also ties same-class cases, irrelevant for AUC.
The EEG margins must be fixed independently of the *split*. This is not an
equation for the performance of an ordinary EEG classifier refitted by fold.
"""
from math import comb
from fractions import Fraction
from collections import defaultdict


def distribution(n,k,folds,target):
    p=Fraction(1,folds);q=1-p
    d=defaultdict(Fraction)
    for a in range(k-target+1):
        for b in range(n-k-1+target+1):
            u=Fraction(comb(k-target,a)*comb(n-k-1+target,b))
            d[Fraction(a+target,1+a+b)]+=u*p**(a+b)*q**(n-1-a-b)
    assert sum(d.values())==1
    return d


def forecast(n,k,repeats,folds=5):
    if not all(isinstance(t,int) and not isinstance(t,bool)for t in (n,k,repeats,folds))or not (
        0<k<n and n<=256 and repeats>0 and folds>=2):
        raise ValueError('Require 1 <= k < n <= 256, positive repeats and at least two folds')
    a=distribution(n,k,folds,1)
    b=distribution(n,k,folds,0)
    credit=sum(v*w*(int(s>t)+Fraction(s==t,2)) for s,v in a.items()for t,w in b.items())
    p=Fraction(1,folds);q=1-p
    pos=q**(n-k);neg=q**k
    assert a[1]==pos and b[0]==neg
    force=pos+neg-pos*neg
    return dict(n=n,k=k,repeats=repeats,folds=folds,positive_force=float(pos),negative_force=float(neg),
        fraction_forced=float((k*pos+(n-k)*neg)/n),cross_loss_fraction=float(force),
        between_auc=float(credit),within_auc=.5,command_auc=float((Fraction(1,2)+(repeats-1)*credit)/repeats),
        command_force_only_auc=float(Fraction(1,2)+force*(repeats-1)/(2*repeats)))


if __name__=='__main__':
    import json,argparse
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['n','k','repeats']:p.add_argument(k,type=int)
    p.add_argument('--folds',default=5,type=int)
    print(json.dumps(forecast(**vars(p.parse_args())),indent=2))
