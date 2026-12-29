"""Audit binary feedback traces at their recorded precision.

This is a retrospective engineering check. Never pass stopping time, terminal
codes, copied text, displayed trajectories or later samples to a decoder that
is being evaluated as EEG-only. No probabilities or triggers are modified.

All values are integers in millionths. Arguments stay in the order of the
two probability columns. A mapping permutes only the per-side settings and
summary counters. 'same' means identity; 'cross' means reversed.  No naming
convention by itself establishes anatomical left and right.
"""
from dataclasses import dataclass
import numpy as np


def integers(x,shape,lo,hi):
    a=np.asarray(x)
    if (a.shape!=shape or a.dtype.kind not in 'iu' or np.any(a<lo)or np.any(a>hi)):
        raise ValueError('Expected bounded integer arrays and matching shape')
    return a.astype(np.int64)


@dataclass(frozen=True)
class Certificate:
    alignment:str
    prefix:bool
    unique_ends:bool
    complete:bool
    strict:bool
    earlier:int
    simultaneous:int
    exact_boundary:int
    unit_boundary:int
    mismatched:int
    wrong_count_error:int
    hit_count_error:int
    choice:tuple
    hits:tuple
    wrong:tuple
    timeouts:tuple


def syntax(keys):
    """Locked release-specific metadata prediction. Test separately from consistency."""
    lower={str(k).lower()for k in keys}
    old={s+'_threhsold_wronghits'for s in ('lh','rh')}
    new={s+'_wronghits'for s in ('lh','rh')}
    if old<=lower and not new.intersection(lower):return 'same'
    if new<=lower and not old.intersection(lower):return 'cross'
    return None


def trace(p,lengths,settings):
    if np.ndim(lengths)!=1 or not len(lengths):raise ValueError('Need nonempty trial lengths')
    n=len(lengths)
    length=integers(lengths,(n,),1,len(p))
    a=integers(p,(int(length.sum()),2),0,1000000)
    if np.max(abs(a.sum(1)-1000000))>1:raise ValueError('Two probability columns must sum to one at declared precision')
    theta=integers(settings,(2,),1,1000000)
    ends=np.cumsum(length)-1
    return a,theta,ends


def prefixes(p,lengths,settings):
    """No target, outcome, or summary counts. Exclude both terminal readings.

    A column assignment is necessary if no earlier sample reaches either
    prescribed criterion. It need not be sufficient. A trace stopping without
    a crossing can be a timeout. Checking both assignments is exhaustive only
    for the two-label model and the supplied observed trajectory.
    """
    a,theta,ends=trace(p,lengths,settings)
    prior=np.ones(len(a),bool);prior[ends]=False
    peak=a[prior].max(0) if prior.any()else np.array([-1,-1])
    return tuple(name for name,t in [('same',theta),('cross',theta[::-1])] if np.all(peak<t))


def certify(p,lengths,settings,cue,hit_code,log_hits,log_wrong):
    """Return both consistency tests without choosing a preferred repair.

    A terminal non-crossing is compatible with a timeout. This routine does
    not certify elapsed seconds or the absence of missing unlogged ticks.
    A complete result verifies the supplied hit flags and the two per-side
    correct/incorrect command totals. Strict additionally requires every
    comparison to be more than one integer unit from equality. If the two
    inputs were independently rounded to nearest, their comparison then
    cannot invert within the last-place uncertainty. Units are fixed by
    measurement precision, not fitted or tuned. Unknown stop mechanisms
    or inconsistent labels must be investigated before interpretation.
    """
    a,theta,ends=trace(p,lengths,settings)
    n=len(ends)
    y=integers(cue,(n,),0,1)
    code=integers(hit_code,(n,),0,1)
    h=integers(log_hits,(2,),0,n)
    w=integers(log_wrong,(2,),0,n)
    if h.sum()+w.sum()>n:raise ValueError('More recorded commands than trials')
    starts=np.r_[0,ends[:-1]+1]
    certs=[]
    for key,order in [('same',[0,1]),('cross',[1,0])]:
        gap=a-theta[order]
        on=gap>=0
        both=on[ends].all(1)
        before=on.any(1);before[ends]=False
        early=np.logical_or.reduceat(before,starts)
        response=np.where(on[ends].any(1),on[ends].argmax(1),-1)
        response[both]=-2
        got=(response==y)
        wrong=(response>=0)&~got
        timeout=response==-1
        def count(rows):return np.bincount(y[rows],minlength=2)
        hitct,errct,expct=map(count,[got,wrong,timeout])
        hiterr=int(abs(hitct-h[order]).sum())
        wrongerr=int(abs(errct-w[order]).sum())
        mismatch=int(np.count_nonzero(code!=got))
        exact=int((gap==0).sum())
        boundary=int((abs(gap)<=1).sum())
        ok=not (early.any()or both.any()or mismatch or hiterr or wrongerr)
        certs.append(Certificate(key,not bool(early.any()),not bool(both.any()),ok,ok and boundary==0,
                 int(early.sum()),int(both.sum()),exact,boundary,mismatch,wrongerr,hiterr,
                 tuple(map(int,response)),tuple(map(int,hitct)),tuple(map(int,errct)),tuple(map(int,expct))))
    assert tuple(c.alignment for c in certs if c.prefix)==prefixes(a,lengths,theta)
    return tuple(certs)
