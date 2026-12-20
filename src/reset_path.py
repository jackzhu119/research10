"""S101. Identify sample versus parameter transfer from two boundary clocks."""
from dataclasses import dataclass
import numpy as np
from occupancy import rolling
from physical_replay import INITIAL_GAIN
from clock_exit import Epochs
from startup_moments import location_scale
from contact_fast import batch

@dataclass
class History:
    raw:Epochs
    mu:np.ndarray
    sd:np.ndarray
    empty:np.ndarray
    def normalized(self,ix):
        x=self.raw.x
        return (np.concatenate([x[i] for i in ix])-np.repeat(self.mu[ix],self.raw.n[ix],axis=0))/np.repeat(
                   self.sd[ix],self.raw.n[ix],axis=0)
    def predict(self,ix):
        q=self.raw
        # A first packet of one update gives a pending moment of zero variance.
        # Such hypothetical states cannot certify contact. Keep them unresolved.
        good=np.isfinite(self.sd[ix]).all(1)
        out=np.full((len(ix),2),-1,int)
        idx=ix[good]
        if len(idx):out[good]=batch(self.normalized(idx),q.n[idx],feedback=1.5,cap=q.cap)
        return out
    def parameter(self,other):
        """Keep other affine only on empty axes."""
        assert self.raw is other.raw
        return History(self.raw,np.where(self.empty,other.mu,self.mu),np.where(self.empty,other.sd,self.sd),self.empty)

def history(a,rule,first):
    if a.missing or rule[0]!='carry':raise ValueError('Require complete activity and a carry law')
    idx=np.flatnonzero(a.run>=first);assert len(idx)
    s=Epochs(a.run[idx],a.command[idx],a.n[idx],[a.x[i] for i in idx],0,a.dim,a.cap)
    mom,count=rolling(s,rule)
    e=count.max(-1)==0
    mu,sd=location_scale(mom[:,:,1])
    mu[e]=0.;sd[e]=1/INITIAL_GAIN
    assert np.isfinite(mu).all() and np.all(np.isfinite(sd)|(count.sum(-1)==1))
    full=np.full((len(a.n),a.dim),np.nan)
    out=History(a,full.copy(),full.copy(),np.zeros(full.shape,bool))
    out.mu[idx]=mu;out.sd[idx]=sd;out.empty[idx]=e
    return out

def select(duration,predictions):
    """Only the two observed durations and the two first-contact ticks. No reached codes."""
    if np.shape(duration)!=(2,) or tuple(predictions)!=('C','P','Z') or any(np.shape(v)!=(2,) for v in predictions.values()):
        raise ValueError('Use two opening clocks per candidate')
    ok=''.join(k for k,v in predictions.items() if np.array_equal(duration,v))
    return ok or 'none',ok[0] if ok else 'C'

def infer(a,rule):
    h={r:history(a,rule,r) for r in (1,2,3)}
    last_reset=1
    for r in (2,3):
        ix=np.flatnonzero(a.run==r)
        assert len(ix)>2
        c=h[last_reset]
        z=h[r];p=z.parameter(c)
        states={'C':c,'P':p,'Z':z}
        subset=ix[:2]
        clocks={k:v.predict(subset)[:,1] for k,v in states.items()}
        feasible,chosen=select(a.n[subset],clocks)
        models={'C':h[1],'P':z.parameter(h[r-1]),'Z':z,'inferred':states[chosen]}
        yield dict(run=r,prior_start=last_reset,feasible=feasible,chosen=chosen),models,ix[2:]
        if chosen!='C':last_reset=r
