"""Audit two consecutive binary decisions on a single recording, without tuning.

truth is 0/1 with shape (T,), continuous[t] says that t and t+1 can be paired.
baseline and current are decisions with shape (T,) or (methods_or_masks,T).
The optional first dimension is averaged after measuring each row. Do not mix
people in this dimension. Use only true temporal neighbours and confirmed
uninterrupted runs, no missing labels. There is no training in this module.
"""
import argparse,json
import numpy as np


def binary(a):
    x=np.asarray(a)
    if x.dtype.kind not in 'biuf' or not np.isin(x,[0,1]).all():
        raise ValueError('Expected only finite binary decisions')
    return x.astype(bool)


def rematched(y,hit,continuous):
    """Condition on the run, actual request order and per-hand hit totals.
    Return expected joint success per eligible edge after reassigning outcomes
    uniformly within each run and hand, without replacement.
    """
    edge=np.flatnonzero(continuous)
    block=np.r_[0,np.cumsum(~continuous)]
    group=block*2+y
    n=np.bincount(group)
    a,b=group[edge],group[edge+1]
    same=(a==b).astype(int)
    den=n[a]*(n[b]-same)
    if not (den>0).all():raise ArithmeticError('Invalid edge exposure')
    h=np.stack([np.bincount(group,weights=s) for s in hit])
    return h[:,a]*(h[:,b]-same)/den


def compare(truth,continuous,baseline,current):
    y,q,old,new=map(binary,[truth,continuous,baseline,current])
    if y.ndim!=1 or len(y)<2 or q.shape!=(len(y)-1,):
        raise ValueError('Use one T-vector of truth and T-1 continuity flags')
    if old.shape!=new.shape or old.ndim not in (1,2) or old.shape[-1]!=len(y) or not old.size:
        raise ValueError('Both decision arrays must be the same nonempty shape')
    old,new=map(np.atleast_2d,(old,new))
    edge=np.flatnonzero(q)
    change=y[edge]!=y[edge+1]
    result={'observations':len(y),'series':len(old),'eligible':len(edge),'parts':{}}
    if not edge.size:return result
    def evaluate(pred):
        hit=pred==y
        a=hit[:,edge].astype(int);b=hit[:,edge+1].astype(int)
        switch=pred[:,edge]!=pred[:,edge+1]
        pattern=(switch==change)
        c=a*b;w=(1-a)*(1-b)
        # State identities apply to EVERY edge before any averaging.
        if not np.array_equal(c+w,pattern) or not np.array_equal(c-w,a+b-1):
            raise ArithmeticError('Binary pair accounting')
        expected=rematched(y,hit,q)
        return dict(both=c,wrong=w,pattern=pattern,signed=c-w,
                    pattern_component=pattern*.5,direction_component=(c-w)*.5,
                    endpoint_hit=(a+b)*.5,output_switch=switch,rematched=expected,
                    timing_residual=c-expected)
    pre=evaluate(old);post=evaluate(new)
    for part,use in [('opposite',change),('same',~change),('all',np.ones_like(change))]:
        if not use.any():continue
        def average(x):return float(x[:,use].mean())
        before={k:average(a)for k,a in pre.items()}
        after={k:average(a)for k,a in post.items()}
        delta={k:after[k]-before[k]for k in pre}
        if not abs(delta['both']-delta['pattern_component']-delta['direction_component'])<1.e-13:
            raise ArithmeticError('Additive accounting')
        flow={}
        # A changed output need not be a changed pair outcome.
        for i,name in enumerate(['wrong','partial','both']):
            for j,label in enumerate(['wrong','partial','both']):
                left=(pre['signed']==i-1)
                right=(post['signed']==j-1)
                flow[name+'_to_'+label]=average(left&right)
        if abs(sum(flow.values())-1)>1.e-13:raise ArithmeticError('Flow mass')
        result['parts'][part]=dict(pairs=int(use.sum()),baseline=before,current=after,
                                   change=delta,flow=flow)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',help='NPZ containing truth, continuous, baseline and current')
    args=p.parse_args()
    with np.load(args.input,allow_pickle=False)as z:
        if len(z.files)!=4 or set(z.files)!={'truth','continuous','baseline','current'}:
            raise ValueError('Expected exactly truth, continuous, baseline and current')
        out=compare(**dict(z))
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=='__main__':main()
