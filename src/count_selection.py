"""Select between two recorded flash-score streams on the same holdout folds.
Requires historical labels for all validation rows and the true fixed quota.
Counterfactual scores are never reconstructed. The matched criteria ignore
cross-stratum comparisons, hence are invariant if the score order *and ties*
within each fold and remaining-count stratum are preserved. They cannot
remove contamination that changes that order. Return no standardized choice
without within-cycle AND separate-cycle matched case-control support.
"""
import numpy as np
from count_ledger import Ledger,pairs,rate

METRICS=('ordinary','omit','matched','estimate')


def view(ledger,score):
    a=np.asarray(score)
    if a.shape!=ledger.y.shape or a.dtype.kind not in 'fiu'or not np.isfinite(a).all():
        raise ValueError('Need one finite score per event')
    r=ledger.evaluate(a)
    levels=[]
    for j in np.unique(ledger.f):
        mask=ledger.f==j
        row=pairs(ledger.y[mask],a[mask],np.zeros(int(mask.sum()),int))
        if not row[0]:raise ValueError('Both roles needed in every validation fold')
        levels.append(rate(row))
    return dict(ordinary=float(np.mean(levels)),**r)


def credit(x):
    """Return credit for the second model. Equal weight for numerical ties."""
    a,b=x
    if not np.isfinite([a,b]).all():return None
    return 1. if b-a>1.e-12 else 0. if a-b>1.e-12 else .5


def compare(y,fold,cycle,n,k,first,second):
    z=Ledger(y,fold,cycle,n,k)
    records=[view(z,x)for x in [first,second]]
    a=records[0]
    out={'events':len(y),'cycles':z.cycles,'forced':a['forced'],'support':a['status']}
    for unit in ['plain','omit','within','between']:out[unit+'_pairs']=a[unit+'_pairs']
    for k in METRICS:
        q=[r[k]for r in records]
        out[k]=dict(auc=[float(x)if np.isfinite(x)else None for x in q],second_weight=credit(q))
    return out
