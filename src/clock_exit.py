"""Estimate a routed exposure law from exit times. No endpoint or motion arguments."""
from dataclasses import dataclass
import numpy as np
from memory_law import timeline,predictor,pooled,valid,AGES,INIT

PATHS=('HH','HV','VH','VV')
@dataclass
class Epochs:
    run:np.ndarray
    command:np.ndarray
    n:np.ndarray
    x:list
    missing:int=3
    dim:int=2
    cap:int=151
    def __post_init__(self):
        assert len(self.x)==len(self.run)==len(self.command)==len(self.n)
        assert np.isin(self.command,np.arange(1,1+2*self.dim)).all()
        assert self.dim in (1,2) and self.missing in (0,3)
        assert (np.diff(self.run)>=0).all()
        assert all(v.shape==(max(n-self.missing,0),self.dim) for n,v in zip(self.n,self.x,strict=True))
        assert self.cap in (151,226) and (self.n>0).all() and (self.n<=self.cap).all()
    def prior(self,reverse=False):
        idx=np.concatenate([np.flatnonzero(self.run==r)[::(-1 if reverse else 1)] for r in (1,2)])
        return Epochs(self.run[idx],self.command[idx],self.n[idx],[self.x[i] for i in idx],self.missing,self.dim,self.cap)
    def events(self):
        steps=self.x if self.dim==2 else [v.repeat(2,axis=1) for v in self.x]
        return timeline(steps,self.run,self.command,self.n,missing=self.missing)

def histories(a,run,ages):
    """Yield balanced moments for each route and initialization, including previously seen targets."""
    ix=np.flatnonzero(a.run==run)
    t=a.events()
    p=pooled(t,ix)
    if not valid(p).all():raise ValueError('Unavailable pilot data')
    pri=predictor(t,ix,0,ages)
    fresh=predictor(t,ix,run,ages)
    # dims: N x pair x age x axis x moment
    def pair(q):
        return q.reshape(len(ix),2,2,-1,2,2).mean(2)
    h=pair(pri);f=pair(fresh)
    h=np.where(valid(h)[...,None],h,p[:,None,None])
    f=np.where(valid(f)[...,None],f,h)
    return ix,p,h,f

def pairs(d):
    """Pairwise relative absolute differences for nonnegative radii, with zero for 0/0."""
    if len(d)<2:raise ValueError('Need two early stops')
    if (d<0).any() or not np.isfinite(d).all():raise ValueError('Radii must be finite and nonnegative')
    # Accumulate pairs in stripes to bound temporary storage.
    s=np.zeros(d.shape[1:])
    for j in range(1,len(d)):
        den=d[j]+d[:j]
        a=abs(d[j]-d[:j])
        np.divide(a,den,out=a,where=den>0)
        s+=a.sum(axis=0)
    return s*(2./(len(d)*(len(d)-1)))

def displacements(a,ix,mom):
    z=np.stack([a.x[i].sum(0) for i in ix])
    n=np.maximum(a.n[ix]-a.missing,0)
    shape=(len(ix),)+(1,)*(mom.ndim-3)
    mu=mom[...,0];sd=np.sqrt(mom[...,1]-mu**2)
    return (z.reshape(*shape,a.dim)-n.reshape(*shape,1)*mu)/sd

def routes(dim):
    return PATHS if dim==2 else ('H',)

def profile(a,ages=AGES):
    if (a.run>2).any():raise ValueError('Only training runs are allowed')
    ix,_,h,f=histories(a,2,ages)
    ok=(a.n[ix]<a.cap)&(a.n[ix]>a.missing)
    out=[]
    for q in [h,f]:
        z=abs(displacements(a,ix[ok],q[ok,:,:,:a.dim]))
        if a.dim==2:
            r=np.maximum(z[...,0][:,[0,0,1,1]],z[...,1][:,[0,1,0,1]])
        else:r=z[:,:1,:,0]
        out.append(pairs(r))
    return np.stack(out)

def minimum(cost,ages=AGES):
    assert np.isfinite(cost).all()
    i,j,k=np.unravel_index(cost.argmin(),cost.shape)
    route=routes(1 if cost.shape[1]==1 else 2)
    return (INIT[i],route[j],int(ages[k])),int(np.sum(cost==cost.min()))

def models(a,laws,run=3):
    ages=sorted(set(m for _,_,m in laws.values() if m>0))
    if not ages:ages=[750]
    ix,p,h,f=histories(a,run,ages)
    out={}
    for name,(init,route,m) in laws.items():
        if route=='P':q=p[:,:a.dim]
        else:
            assert route in routes(a.dim)
            v=[h,f][INIT.index(init)]
            q=np.stack([v[:,int(r=='V'),ages.index(m),j] for j,r in enumerate(route)],axis=1)
        out[name]=q
    return ix,out
