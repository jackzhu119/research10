"""S115. Binary history inversion from first contacts and/or interior increments."""
from dataclasses import dataclass
import numpy as np
from history_transfer import contact,parameters,increments,signature
from state_graph import graph,advance,memory
from anchored import probabilities

def antecedents(other,initial,m):
    """State bank from other recordings only. The focal recording is absent."""
    if tuple(initial)==(0.,0.):return {()}
    found=set()
    for key,alts in graph(other).items():
        s=other[key]
        if s.truncated:continue
        for h in alts:
            par,state=advance(s,h)
            if signature(par)==tuple(initial):
                found.add(())
                if s.m==m:found.add(state)
    return found

@dataclass
class Trace:
    anchor:np.ndarray
    inputs:list
    m:int
    feedback:float
    initial:np.ndarray
    # Only required by the increment and joint evidence tests.
    positions:list|None=None

def update(m,state,x,k):
    b=memory(m,state)
    b.update(k,x)
    return tuple(tuple(z) for z in b.by)

def infer(d,prior,channel):
    """Each distinct order gets equal mass regardless of number of surviving prior states."""
    if channel not in ('T','M','J'):raise ValueError('Unrecognized constraint')
    if len(d.anchor)!=2 or not np.isin(d.anchor,[1,2]).all():raise ValueError('Two binary anchors required')
    n=len(d.inputs)-3
    if n<1:raise ValueError('No hidden labels')
    if channel!='T' and len(d.positions)!=len(d.inputs):raise ValueError('Missing movement observations')
    if any(len(x)<1 or len(x)>47 for x in d.inputs):raise ValueError('Packet length outside protocol')
    live={((),s) for s in prior}
    answer=np.full((n+1,n,2),.5);sets=[]
    for j,x in enumerate(d.inputs):
        good=set()
        for seq,state in live:
            par=d.initial if j==0 else parameters(memory(d.m,state))
            if channel!='M' and contact(x,par,d.feedback)[1]!=len(x):continue
            if channel!='T' and increments(x,d.positions[j],par,2047.5*.128/d.feedback)[2]!=0:continue
            good.add((seq,state))
        if j>=2:
            idx=j-2
            orders={seq for seq,_ in good}
            sets.append(orders)
            if idx and orders:answer[idx,:idx]=probabilities(np.array(sorted(orders)),2,False)
            if idx==n:break
        next_labels=(int(d.anchor[j]),) if j<2 else (1,2)
        live={(seq if j<2 else seq+(k,),update(d.m,s,x,k)) for seq,s in good for k in next_labels}
    return answer,sets

def score(p,sets,y):
    n=len(y);a=np.arange(n)
    if p.shape!=(n+1,n,2) or len(sets)!=n+1:raise ValueError('Wrong prediction horizon')
    if not np.isin(y,[1,2]).all():raise ValueError('Need binary labels')
    assert (p[a,a]==.5).all()
    out=[]
    for lag,t in [('now',a),('next',a+1),('end',np.full(n,n))]:
        m=p[t,a,y-1]
        out.append(dict(lag=lag,events=n,correct=(m>.5).sum()+.5*(m==.5).sum(),
            mass=m.sum(),singleton=np.isin(m,[0.,1.]).sum(),error=(m==0).sum(),
            supported=sum(bool(sets[k]) for k in t),truth_supported=sum(tuple(y[:k]) in sets[k] for k in t),
            final_orders=len(sets[-1]),unique=int(len(sets[-1])==1),true_order=int(tuple(y) in sets[-1])))
    return out
