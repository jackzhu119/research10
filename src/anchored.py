"""S113. Exact posterior of unknown prompts after one measured calibration packet."""
from itertools import permutations
from functools import lru_cache
import numpy as np

@lru_cache(maxsize=3)
def all_packets(route):
    seq=permutations(range(1,len(route)*2+1))
    if route=='HH':seq=(row for row in seq if row.index(3)<row.index(4))
    return np.array(list(seq),np.int64)

def probabilities(labels,d,vertical_exchange):
    """Empirical mass of each name, restoring suppressed vertical flips."""
    if len(labels)==0:return np.full((labels.shape[1],d),1/d)
    n,t=labels.shape
    m=np.bincount((np.arange(t)*d+labels-1).ravel(),minlength=t*d).reshape(t,d).astype(float)
    if vertical_exchange:m[:,2:]=m[:,2:].mean(axis=1,keepdims=True)
    return m/n

def posterior(clock,anchor):
    """Return all history marginals at each observation horizon. No access to hidden labels."""
    w=2*clock.dim;T=len(clock.n);last=T-T%w
    if len(anchor)!=w or last<=w or T-last>1:raise ValueError('One anchor packet, then whole packet(s) plus optional last tick stream')
    if not np.all(np.isin(anchor,np.arange(1,w+1))):raise ValueError('Invalid anchors')
    rows=np.ones((1,T),np.int64)
    rows[0,:w]=anchor
    support=np.ones(T+1,bool)
    # p[t,i,k] knows only completed inputs 0 ... t-1.
    p=np.full((T+1,last,w),1./w)
    q=all_packets(clock.route)
    for i in range(w,T):
        if i%w==0 and i<last:
            nr=len(rows)
            rows=np.repeat(rows,len(q),axis=0)
            rows[:,i:i+w]=np.tile(q,(nr,1))
        # Unknown current label does not affect its own clock.
        rows=rows[clock.mismatch(rows,i,i+1)>i]
        if not len(rows):
            support[i+1:]=False
            break
        end=min((i//w+1)*w,last)
        p[i+1,w:end]=probabilities(rows[:,w:end],w,clock.route=='HH')
        if i%w==0 and i<last:
            assert np.all(p[i+1,i]==1./w)
    return p,support

def metrics(z):
    """Scoring occurs only after all marginals have been fixed."""
    w=2*len(z.route)
    p,support=posterior(z.engine(),z.prompt[:w])
    T=len(z.prompt);last=T-T%w
    positions=np.arange(w,last)
    truth=z.prompt[positions]-1
    regular=np.all(np.sort(z.prompt[:last].reshape(-1,w))==np.arange(1,w+1))
    slices=[]
    for tag,delay in [('before',-1),('now',0),('next',1),('packet',w),('end',T)]:
        horizon=np.minimum(positions+1+delay,T)
        mass=p[horizon,positions]
        vote=mass==mass.max(axis=1,keepdims=True)
        prob=vote/vote.sum(axis=1,keepdims=True)
        hits=prob[np.arange(len(truth)),truth]
        axis=hits+prob[np.arange(len(truth)),truth^1]
        for j in range(w):
            mask=positions%w==j
            if j==0 and delay<=0:assert np.all(hits[mask]==1./w)
            slices.append(dict(**z.fields(),regular=regular,slot=j+1,at=tag,events=mask.sum(),
                supported=support[horizon[mask]].sum(),named=hits[mask].sum(),axis_hit=axis[mask].sum(),
                true_mass=mass[mask,truth[mask]].sum(),unique=(mass[mask].max(1)==1.).sum(),
                unique_ok=(mass[mask,truth[mask]]==1.).sum()))
    return slices
