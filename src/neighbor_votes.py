"""S597. Observational diagnostics only. The true cell is required.

For two distractors with identical intersection with target flashes, all
shared target terms cancel. Matched differences must equal differences
computed after removing every true-target flash. We check this per pair.
This does not equalize presentation times or all competing letters.
"""
import numpy as np


def groups(target):
    n=np.arange(36)
    if not isinstance(target,(int,np.integer))or target<0 or target>=36:
        raise ValueError('target in 0..35 required')
    r=abs(n//6-target//6);c=abs(n%6-target%6)
    return dict(side=(r+c==1),diagonal=(r==1)&(c==1),remote=np.maximum(r,c)>1)


def half(a):
    return (a>1.e-10)+.5*(abs(a)<=1.e-10)


def compare(mask,score,tick,target):
    """One physical command, absolute row-major coordinates and recorded clock."""
    s=np.asarray(score,float)
    a=np.asarray(mask);t=np.asarray(tick)
    if s.ndim!=1 or a.shape!=(len(s),36)or not len(s) or t.shape!=s.shape:
        raise ValueError('one command required')
    if not np.isin(a,[0,1]).all()or not np.isfinite(s).all()or not np.isfinite(t).all():
        raise ValueError('invalid command')
    if len(np.unique(t))!=len(t):raise ValueError('physical clock not unique')
    if not a.sum(0).min()or np.ptp(a.sum(0)):raise ValueError('uniform exposure required')
    a=a.astype(bool)
    g=groups(target)
    positive=a[:,target]
    co=a[positive].T
    neg=~positive
    z=s@a
    zero=s[neg]@a[neg]
    ordered=np.argsort(t)
    vicinity=positive[ordered].copy()
    vicinity[1:]|=positive[ordered[:-1]]
    vicinity[:-1]|=positive[ordered[1:]]
    keep=np.empty_like(neg);keep[ordered]=~vicinity
    assert not np.any(keep&positive)
    no_near=s[keep]@a[keep]
    count=a[keep].sum(0)
    ref=np.flatnonzero(g['remote'])
    win=(z>=z.max()-1.e-10)
    actual=win/win.sum()
    best=z.copy();best[target]=-np.inf
    selected=best>=best.max()-1.e-10
    support=selected/selected.sum()
    stats=dict(wrong=1-actual[target],options=35,eligible_neg=int(keep.sum()))
    for name,b in g.items():
        stats[name+'_slots']=int(b.sum())
        stats[name+'_votes']=support[b].sum()
        stats[name+'_errors']=actual[b].sum()
        stats[name+'_target_flashes']=co[b].sum(1).mean()
    np.testing.assert_allclose(sum(stats[k+'_errors'] for k in g),stats['wrong'],atol=1.e-12)
    rows=[]
    for label in ('side','diagonal'):
        near=np.flatnonzero(g[label])
        i,j=np.ix_(near,ref)
        diff=z[i]-z[j]
        common=(co[i]==co[j]).all(axis=2)
        exact=(zero[i]-zero[j])
        err=float(np.max(abs(diff[common]-exact[common]),initial=0.))
        if err>1.e-10 or not np.array_equal(half(diff[common]),half(exact[common])):
            raise ArithmeticError('shared contributions did not cancel')
        subset=common&(count[i]==count[j])&(count[i]>0)
        full=np.ones_like(common,bool)
        for test,allow,values in [('unmatched',full,diff),('exact',common,diff),
                                   ('temporal_reference',subset,diff),
                                   ('temporal_removed',subset,no_near[i]-no_near[j])]:
            den=allow.sum(1)
            valid=den>0
            u=half(values)
            v=(u*allow).sum(1)
            est=np.mean(v[valid]/den[valid])if valid.any()else np.nan
            rows.append(dict(region=label,match=test,supported=int(valid.any()),
                       neighbors=len(near),eligible_neighbors=int(valid.sum()),
                       pairs=int(allow.sum()),available=len(ref)*len(near),
                       incorrect_weight=float(v.sum()),tie_count=int(np.sum(allow&(u==.5))),
                       probability=est,cancellation_error=err))
    return stats,rows
