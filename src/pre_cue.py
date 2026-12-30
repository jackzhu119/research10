"""Deterministic hardware-status check for signed BDF readings.
No diagnosis of biological state. Requires the original integer codes.
"""
import numpy as np


def rail_status(prefix,low,high):
    """Return -1,0,1 if the complete prefix is at a hardware limit or neither."""
    x,l,h=map(np.asarray,(prefix,low,high))
    if (x.ndim!=3 or not all(x.shape)or any(t.dtype.kind not in 'iu'for t in (x,l,h))
            or l.shape!=h.shape or l.shape!=(x.shape[1],)or (l>=h).any()
            or np.any(x.min(2)<l)or np.any(x.max(2)>h)):
        raise ValueError('Supply original integer ADC codes and their per-site limits')
    return (x==h[None,:,None]).all(2).astype(np.int8)-(x==l[None,:,None]).all(2).astype(np.int8)


def status_table(flag,truth):
    p=np.asarray(flag);s=np.asarray(truth)
    if (p.shape!=s.shape or p.ndim!=2 or not all(p.shape)
            or not np.isin(p,[-1,0,1]).all()or not np.isin(s,[-1,0,1]).all()):
        raise ValueError('Need matched command by site status tables')
    active=(s!=0).any(1)
    alert=(p!=0).any(1)
    match=(s==p).all(1)
    i=np.flatnonzero(active)
    first=int(i[0]) if len(i)else len(s)
    return dict(sessions=1,sessions_flagged=int(alert.any()),affected=int(active.any()),
        trials=len(p),positive=int(active.sum()),alarms=int(alert.sum()),detected=int((alert&active).sum()),
        exact_set=int((active&match).sum()),unmatched=int((alert&~active).sum()),missed=int((active&~alert).sum()),
        site_trials=s.size,positive_sites=int((s!=0).sum()),correct_sites=int(((s!=0)&(p==s)).sum()),
        missed_sites=int(((s!=0)&(p!=s)).sum()),extra_sites=int(((p!=0)&(p!=s)).sum()),
        flagged_before_onset=int(alert[:first].sum()) if len(i)else 0,
        detected_at_onset=int(alert[first])if len(i)else 0,
        exact_at_onset=int(match[first])if len(i)else 0,
        after_first_alarm=int(active[np.flatnonzero(alert)[0]+1:].sum())if alert.any()else 0)
