"""Separate recovering a reference decision from actually being correct."""
import numpy as np
from personal_quiet import hand_stats


def utility(y,truth,observed):
    y=np.asarray(y);a=np.asarray(truth);b=np.asarray(observed)
    if a.ndim!=1 or a.shape!=y.shape or a.dtype!=bool or b.dtype!=bool:
        raise ValueError('Expect paired binary actions and one common reference')
    h=hand_stats(y,b)
    weights=np.where(y==0,.5/(y==0).sum(),.5/(y==1).sum())
    correct=a==y
    same=b==a
    agree_right=(same&correct)@weights
    agree_wrong=(same&~correct)@weights
    repairs=(~same&~correct)@weights
    costs=(~same&correct)@weights
    np.testing.assert_allclose(h['ba'],agree_right+repairs,atol=1e-12)
    np.testing.assert_allclose(h['ba']-correct@weights,repairs-costs,atol=1e-12)
    return dict(agreement=same.mean(-1),balanced_agreement=agree_right+agree_wrong,
           ba=h['ba'],lower=h['lower'],aligned_correct=agree_right,aligned_wrong=agree_wrong,
           repairs=repairs,harms=costs,corrected_count=(~same&~correct).sum(-1),
           spoiled_count=(~same&correct).sum(-1),flips=(~same).sum(-1))


def ledger(ba,agree_right,agree_wrong):
    effect=ba[0]-ba[1]
    restored=agree_right[0]-agree_right[1]
    repeated=agree_wrong[0]-agree_wrong[1]
    np.testing.assert_allclose(effect,restored-repeated,rtol=0,atol=1.e-12)
    return dict(ba_change=effect,correct_agreement=restored,wrong_agreement=repeated,
                balanced_agreement=restored+repeated)


def exchange(gap,prediction,seed=665,count=49999):
    """Random matching test. Permute entire donors, never individual trials."""
    g=np.asarray(gap)
    n=len(g)
    p=np.asarray(prediction)
    if (n<2 or g.shape!=(n,) or p.shape!=(n,n)or not np.isin(p,[-1,0,1]).all()
            or not (np.abs(g)<=1).all()or type(count)!=int or count<1):
        raise ValueError('Need signed gaps and one recipient x donor direction table')
    w=g[:,None]*p/2
    idx=np.arange(n)
    v=w[idx,idx]
    others=(w.sum(1)-v)/(n-1)
    rng=np.random.default_rng(seed)
    total=0
    for step in range(0,count,5000):
        chosen=rng.permuted(np.broadcast_to(idx,(min(count-step,5000),n)),axis=1)
        sample=w[idx,chosen].mean(1)
        total+=np.count_nonzero(abs(sample-w.mean())>=abs(v.mean()-w.mean())-1.e-12)
    return others,float((1+total)/(count+1))
