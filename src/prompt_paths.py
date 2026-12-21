"""S123. Four prompt phase histories, no physical input, timing or outcomes.
The starting offset represents missing earlier slots whose identities are
unknown. Only the observed prefix must embed in a permutation.
"""
from itertools import product
import numpy as np
CHOICES=tuple(''.join(p) for p in product('CR',repeat=2))
CHANGE=np.array([[k=='R' for k in path] for path in CHOICES])

def tracks(y,run,width,offset=0):
    if width not in (2,4) or offset not in range(width):raise ValueError('Unexpected group or offset')
    y=np.asarray(y);run=np.asarray(run)
    if y.ndim!=1 or len(y)==0 or y.shape!=run.shape or not np.isin(y,np.arange(1,width+1)).all():
        raise ValueError('Malformed prompts')
    if run[0]!=1 or (np.diff(run)<0).any() or (np.diff(run)>1).any() or run[-1]>3:raise ValueError('Three ordered runs only')
    conflict=np.zeros((len(y),4),int)
    closed=np.zeros_like(conflict)
    for j,policy in enumerate(CHOICES):
        seen=set();position=offset;bad=False;unknown=offset>0
        for i,(v,r) in enumerate(zip(y,run,strict=True)):
            if i and r!=run[i-1] and policy[r-2]=='R':
                position=0;seen=set();bad=False;unknown=False
            if v in seen and not bad:
                conflict[i,j]=1;bad=True
            seen.add(v);position+=1
            if position==width:
                closed[i,j]=not unknown
                seen=set();position=0;bad=False;unknown=False
    return conflict,closed

def resolve(survivors):
    """0=carry, 1=reset, -1=ambiguous, -2=no path. Do not count identical actions twice."""
    q=np.asarray(survivors,bool)
    if q.shape[-1]!=4:raise ValueError('Four candidate columns required')
    C=np.any(q[...,None]&~CHANGE,axis=-2)
    R=np.any(q[...,None]&CHANGE,axis=-2)
    return np.where(C&R,-1,np.where(R,1,np.where(C,0,-2)))

def infer(y,run,width,offset=0):
    conflicts,closed=tracks(y,run,width,offset)
    survival=conflicts.cumsum(axis=0)==0
    state=resolve(survival)
    policy=(state==1)@np.array([2,1])
    return policy,state,survival,conflicts,closed
