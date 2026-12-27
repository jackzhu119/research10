"""Audit held K-way choices under specified observable schedule keys. Requires NumPy.

python conditional_choices.py held.npz
Fields (non-pickled arrays): logits[N,K], target[N] zero-based integer, key[N]
integer or string predeclared stimulus identifier, person[N]. Optional ticks[N,T]
integer sample positions. Supply separate files for distinct tasks, units,
rosters, accessible covariates or folds. Use all relevant exposure columns.
Do not put target annotations into keys. Key adequacy is a scientific assumption.
Run without an argument for a deterministic synthetic sanity check.
"""
from collections import defaultdict
import argparse
import json
from pathlib import Path
import numpy as np

def _vector(x,n,name):
    x=np.asarray(x)
    if x.shape!=(n,) or x.dtype.kind not in 'iuSU':
        raise ValueError(name+' must be a complete one-dimensional integer/string array')
    if x.dtype.kind in 'SU' and np.any(np.char.str_len(np.char.strip(x))==0):
        raise ValueError(name+' has blank values')
    return x

def _valid(v,target):
    a=np.asarray(v,dtype=np.float64)
    if a.ndim!=2 or a.shape[0]<1 or a.shape[1]<2 or not np.isfinite(a).all():
        raise ValueError('finite [trials, alternatives] score matrix required')
    y=np.asarray(target)
    if y.shape!=(len(a),) or y.dtype.kind not in 'iu' or (y<0).any()or (y>=a.shape[1]).any():
        raise ValueError('one zero-based integer target per trial required')
    return a,y.astype(np.int64)

def votes(scores):
    s=np.asarray(scores,dtype=float)
    if s.ndim!=2 or not np.isfinite(s).all() or s.shape[1]<2:
        raise ValueError('invalid scores')
    q=np.isclose(s,s.max(1,keepdims=True),atol=1e-12,rtol=0)
    return q/q.sum(1,keepdims=True)

def groups(n,*keys):
    cols=[_vector(v,n,'key')for v in keys]
    out=defaultdict(list)
    for j in range(n):out[tuple(c[j]for c in cols)].append(j)
    return [np.asarray(a,dtype=int)for a in out.values()]

def gaps_key(ticks):
    """Convert complete integer sample positions to exact relative timing strata."""
    a=np.asarray(ticks)
    if a.ndim!=2 or a.dtype.kind not in 'iu' or a.shape[1]<2 or (a<0).any() or (a>=2**62).any():
        raise ValueError('complete nonnegative integer sample positions required')
    d=np.diff(a.astype(np.int64),axis=1)
    if (d<=0).any():raise ValueError('onsets must increase')
    return np.unique(d,axis=0,return_inverse=True)[1].reshape(-1)

def check(scores,target,*keys,is_vote=False):
    """Return the full decision score and its exchange reference.

    Exchange all targets within each exact key, averaging equally over all
    permutations without Monte Carlo. For a group of size n with label
    fractions f, the expected hit under exchange is mean_i P_i @ f.
    The numerator of the centered score is the sum over ordered pairs of
    P[i,y_i] - P[i,y_j], divided by n. Equal labels contribute exactly zero.
    Each unequal pair contributes between -1 and +1. Consequently the absolute
    centered score cannot exceed the fraction 1-sum(f^2) of unequal pairs.
    Aggregation is over the original commands. A zero bound returns None.
    No randomization p-value, causal attribution or support extrapolation.
    """
    values,y=_valid(scores,target)
    n,k=values.shape
    P=values if is_vote else votes(values)
    if np.any(P<0)or not np.allclose(P.sum(1),1.,atol=1e-10,rtol=0):
        raise ValueError('vote rows must be probability vectors')
    hit=P[np.arange(n),y]
    strata=groups(n,*keys)
    count=np.zeros(n,int)
    Q=np.zeros(n)
    B=np.zeros(n)
    margin=np.zeros(n)
    balanced=0
    for r in strata:
        c=np.bincount(y[r],minlength=k)
        f=c/len(r)
        count[r]=np.count_nonzero(c)
        B[r]=1.-np.dot(f,f)
        Q[r]=P[r]@f
        margin[r]=values[r,y[r]]-values[r]@f
        balanced+=int(k*c.min())
    use=count>1
    A=hit.mean()
    q=Q.mean()
    d=(hit-Q).mean()
    b=B.mean()
    if abs(d)>b+1.e-9:raise ArithmeticError('bound failed')
    if abs(d)<1.e-14:d=0.
    if not use.any():
        status='no_within_key_label_variation'
    elif np.all(count==k):status='all_labels_observed'
    else:status='partial_support'
    return dict(trials=n,k=k,keys=len(strata),status=status,
                varying=int(use.sum()),all_choices=int((count==k).sum()),balanced_max=balanced,
                hit=float(A),exchange=float(q),excess=float(d),span=float(b),
                fraction=float(d/b)if use.any()else None,
                hit_on_support=float(hit[use].mean())if use.any()else None,
                mean_distinct=float(count.mean()),linear_contrast=float(margin.mean()))

def evaluate(logits,target,key,person,ticks=None):
    v,y=_valid(logits,target)
    k=_vector(key,len(v),'key')
    who=_vector(person,len(v),'person')
    keys={'schedule':(k,)}
    if ticks is not None:
        g=gaps_key(ticks)
        if len(g)!=len(v):raise ValueError('timing row mismatch')
        keys['schedule_and_gaps']=(k,g)
    answer={}
    for mode,cols in keys.items():
        a=check(v,y,who,*cols)
        per=[check(v[r],y[r],*(c[r]for c in cols))for r in groups(len(v),who)]
        a['people']=len(per)
        a['people_with_support']=sum(item['varying']>0 for item in per)
        a['person_macro']={f:float(np.mean([item[f]for item in per]))
                           for f in ('hit','exchange','excess','span')}
        answer[mode]=a
    return answer

def demo():
    # Two repeated stimulus lists. A nuisance-only classifier may be perfect
    # when no other answer occurs for either list.
    k=np.repeat(np.arange(4),4)
    y=np.tile(np.arange(4),4)
    p=np.eye(4)
    who=np.ones(len(k),int)
    return {name:evaluate(v,t,k,who)['schedule'] for name,v,t in [
        ('aliased',p[k],k),('crossed_order_only',p[k],y),('crossed_correct',p[y],y)]}

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path,nargs='?')
    f=parser.parse_args().data
    if f is None:out=demo()
    else:
        with np.load(f,allow_pickle=False)as z:
            out=evaluate(**{k:z[k]for k in ('logits','target','key','person')},ticks=z['ticks']if 'ticks'in z else None)
    print(json.dumps(out,indent=2,allow_nan=False))
