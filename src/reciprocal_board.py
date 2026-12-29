"""S598. Target reversals in observed 6x6 displays. Outcome diagnostic only.

A candidate comparison consists of the same two wrong options under
different targets, with their side and remote statuses reversed. In both
commands the two alternatives have identical target-flash overlap.
An event comparison consists of the same two sets of illuminated cells at
the same two slots and ranks in both commands. Neither set contains either
target. Their side and remote statuses reverse. Subtracting the two
within-command differences removes a command intercept, either option
identity effect or flash identity effect, and (when matched) rank effect.
"""
from functools import lru_cache
from itertools import combinations
import numpy as np
from neighbor_votes import groups,half


@lru_cache(5000)
def support(x,y,target,other,order_x,order_y):
    a=np.frombuffer(x,dtype=np.int8).reshape(-1,36)
    b=np.frombuffer(y,dtype=np.int8).reshape(-1,36)
    p=np.frombuffer(order_x,dtype=np.int32)
    q=np.frombuffer(order_y,dtype=np.int32)
    s=groups(target);u=groups(other)
    ix=np.flatnonzero(s['side']&u['remote'])
    jx=np.flatnonzero(u['side']&s['remote'])
    i,j=np.meshgrid(ix,jx,indexing='ij')
    i,j=i.ravel(),j.ravel()
    da=a[:,i]-a[:,j];db=b[:,i]-b[:,j]
    good=(da[a[:,target]>0]==0).all(0)&(db[b[:,other]>0]==0).all(0)
    fixed=good&(da==db).all(0)
    known=(a==b).all(1)&(p==q)&(a[:,target]==0)&(a[:,other]==0)
    m=known&a[:,s['side']].any(1)&~a[:,~u['remote']].any(1)
    n=known&a[:,u['side']].any(1)&~a[:,~s['remote']].any(1)
    assert not (m&n).any()
    # Remove true-target temporal neighbors only after using actual order.
    ok=known.copy()
    for layout,r,k in [(a,p,target),(b,q,other)]:
        match=layout[:,k].astype(bool)
        ok&=~np.isin(r,np.r_[r[match]-1,r[match]+1])
    return (i[good],j[good]),(i[fixed],j[fixed]),(
            np.flatnonzero(m),np.flatnonzero(n)),(np.flatnonzero(m&ok),np.flatnonzero(n&ok))


def plan(layout,clock,target):
    a=np.ascontiguousarray(layout,dtype=np.int8)
    clock=np.asarray(clock)
    y=np.asarray(target)
    if (a.ndim!=3 or a.shape[-1]!=36 or clock.shape!=a.shape[:2]or not np.isfinite(clock).all()
        or np.any(np.diff(np.sort(clock,axis=1),axis=1)==0)or y.shape!=(len(a),)):
        raise ValueError('command inputs')
    if not np.isin(layout,[0,1]).all()or np.ptp(a.sum(1))or a.sum(1).min()<1:
        raise ValueError('balanced binary mask')
    rank=clock.argsort(1).argsort(1).astype(np.int32)
    orders=[v.tobytes()for v in rank]
    tables=[v.tobytes()for v in a]
    for i,h in combinations(range(len(a)),2):
        if y[i]!=y[h]:
            yield i,h,support(tables[i],tables[h],int(y[i]),int(y[h]),orders[i],orders[h])


def contrast(diff,near,far,rectangular):
    # 'diff' already subtracts command h from command i at each option or slot.
    if rectangular:
        return (diff[near,None]-diff[None,far]).ravel()
    return diff[near]-diff[far]


def reduce(d):
    return dict(n=len(d),mean=float(d.mean()),probability=float(half(d).mean()),
                wins=int((d>1.e-10).sum()),ties=int((abs(d)<=1.e-10).sum()))


def evaluate(a,clock,target,eeg,pz):
    if eeg.shape!=pz.shape or eeg.shape!=a.shape[:2]or not np.isfinite([eeg,pz]).all():
        raise ValueError('two finite readouts')
    votes=np.einsum('nr,nrk->nk',eeg,a)
    roles=a[np.arange(len(a)),:,target].astype(bool)
    zero=np.einsum('nr,nrk->nk',eeg*~roles,a)
    for i,h,four in plan(a,clock,target):
        for k,(near,far)in enumerate(four):
            if not len(near)or not len(far):continue
            tag=['candidate','candidate_fixed','flash','flash_separated'][k]
            if k<2:
                raw=contrast(votes[i]-votes[h],near,far,False)
                err=abs(raw-contrast(zero[i]-zero[h],near,far,False)).max()
                if err>1.e-10:raise ArithmeticError('target votes leaked')
                yield i,h,tag,'logit',float(err),reduce(raw)
            else:
                assert not roles[np.ix_([i,h],np.r_[near,far])].any()
                for name,z in [('logit',eeg),('Pz',pz)]:
                    raw=contrast(z[i]-z[h],near,far,True)
                    yield i,h,tag,name,0.,reduce(raw)
