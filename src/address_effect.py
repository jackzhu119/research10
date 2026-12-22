"""S174. Exact immediate update decomposition for fixed exposure.

A bank holds h raw samples including any pending value. Append n fresh
samples; let H=min(h+n,L), Z=x-c with a common c across the two banks.
The new complete-queue mean minus old complete-queue mean, before the
pending convention, equals

 -(H-h)/H * mean(Z_old)      (occupancy)
 -sum(Z_evicted)/H           (eviction)
 +sum(Z_incoming_retained)/H (incoming).

The common origin cancels since (# retained new - # evicted) = H-h.
Add the original values I(h<L)*x_old[-1]/h - I(H<L)*x_new[-1]/H,
as the pending rule sets the actual sample to physical zero. With both
signs present the difference between two possible locations is half
the difference in their bank updates. If H agrees, both incoming and
new pending contributions cancel. With both histories saturated, only
sums in the displaced bands remain. The mean shift is independent of the
new waveform in both cases, conditional on its length. Standardization
can still affect the resulting velocity.
"""
import numpy as np
from native_signal import History
from paired_feedback import first_images
from reference_race import finish

FIELDS=('dilution','eviction','incoming','pending')
def update(bank,x,L,c):
    h=len(bank);n=min(len(x),L)
    if h==0 or h>L or not n:raise ValueError('Need occupied bank and new samples')
    H=min(h+n,L)
    return np.array([-(H-h)/H*(bank.mean()-c),-(bank[:h+n-H]-c).sum()/H,
        (x[-n:]-c).sum()/H,(bank[-1]/h if h<L else 0.)-(x[-1]/H if H<L else 0.)])

def candidate(banks,x,k,L):
    h=History(length=L)
    for b,q in enumerate(banks):
        if len(q):h.observe(b,q)
    h.observe(k,x)
    return h.affine()

def onset(banks,x,previous,current,L,gain,sample):
    p=int(previous)
    theta=np.array([candidate(banks,x,k,L) for k in (p,1-p)]).T.copy()
    m=theta[0];g=1/theta[1]
    if not np.isfinite(theta).all():raise ArithmeticError('Degenerate reference')
    s=1-2*p;y=1-2*int(current)
    unit=s*gain*(g[0]+g[1])/4
    loc=unit*(m[1]-m[0])
    scale=s*gain*(sample-m.mean())*(g[0]-g[1])/2
    raw=(sample-m)*g*gain*y
    assert abs((raw[0]-raw[1])*.5-y*s*(loc+scale))<1e-8
    display=first_images(theta,sample,gain)
    z=(display-2047.5)*y
    size=np.array(list(map(len,banks)));age=np.minimum(size+len(x),L)
    phase='empty' if not size.min() else ['neither','one','both'][int(np.sum(size==L))]
    effect=np.zeros(4)
    if phase!='empty':
        center=sum(a.sum() for a in banks)/size.sum()
        d=[update(banks[k],x,L,center) for k in (p,1-p)]
        effect=unit*(d[1]-d[0])/2
        if abs(loc-effect.sum())>1e-8:raise ArithmeticError('Invalid decomposition')
        if age[0]==age[1]:assert effect[2]==0
        if phase=='both':assert effect[0]==effect[2]==effect[3]==0
    rows=dict(switch=int(s!=y),phase=phase,matched=int(age[0]==age[1]),location=loc,
              scale=scale,prior_velocity=loc+scale,velocity=y*s*(loc+scale),target_loc=y*s*loc,
              target_scale=y*s*scale,initial=z[0],delta=(z[0]-z[1])*.5,
              direction=(np.sign(z[0])-np.sign(z[1]))*.25,initial_flip=z[1],
              empty_term=loc if phase=='empty' else 0.,**dict(zip(FIELDS,effect,strict=True)))
    return rows,theta

def preference(t,d,truth):
    # Full paired preference, not divided by two.
    ok=np.where(np.asarray(d)==truth,1,-1)
    if t[0]<t[1]:return int(ok[0])
    if t[1]<t[0]:return int(-ok[1])
    return int(ok[0]) if d[0]!=d[1] else 0

def assess(x,L,speed,y,edge,cap):
    if len(x)!=len(y) or not np.isin(y,[0,1]).all():raise ValueError('Two-action stream required')
    banks=[np.array([]),np.array([])]
    for i in range(2,2*(len(x)//2)):
        k=y[i-2];banks[k]=np.concatenate([banks[k],x[i-2]])[-L:]
        a,theta=onset(banks,x[i-1],y[i-1],y[i],L,speed,x[i][0])
        t,d=finish(x[i],speed,theta,cap)
        z=preference(t,d,y[i]+1)
        yield dict(pair=1+i//2,slot='second' if i%2 else 'first',**a,race=z,
          exact=int(edge[i]>=0 and d[0]==edge[i] and min(t[0],len(x[i]))==len(x[i])),
          intended_side=int(d[0]==y[i]+1),eventual_unknown=int(d[1]<0),flip_hit=int(d[1]==y[i]+1))
