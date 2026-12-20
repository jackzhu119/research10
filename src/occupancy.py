"""Vectorized raw-coordinate histories with exact native exposure ages."""
import numpy as np
from startup_moments import METHODS
from memory_law import timeline

def reference(seq,mask,start,m):
    """Trial by coordinate by rule by moment. Actual NaNs (Wang) occupy a clock tick."""
    x=seq[mask]
    end=np.r_[0,mask.cumsum()][start]
    first=np.maximum(end-m,0);count=end-first
    t=np.stack([x,x*x],axis=-1)
    cumulative=np.concatenate([np.zeros((1,*t.shape[1:])),np.nancumsum(t,axis=0)])
    used=np.r_[0,np.cumsum(np.isfinite(x[:,0]))]
    total=cumulative[end]-cumulative[first]
    den=(used[end]-used[first])[:,None,None]
    def divide(a,b):
        return np.divide(a,b,out=np.full_like(a,np.nan),where=b>0)
    observed=np.concatenate([np.full((1,*t.shape[1:]),np.nan),t])
    last=observed[end]
    old=observed[np.where(count>0,first+1,0)]
    incomplete=(count<m)[:,None,None]
    ordinary=divide(total,den)
    always=divide(total-np.nan_to_num(last),den)
    omitted=divide(total-np.nan_to_num(last),den-np.isfinite(last))
    oldest=divide(total-np.nan_to_num(old),den)
    return np.stack([ordinary,np.where(incomplete,always,ordinary),np.where(incomplete,omitted,ordinary),
                     np.where(incomplete,oldest,ordinary),always],axis=2),count

def rolling(a,rule):
    init,route,m=rule
    if init not in ['carry','fresh'] or len(route)!=a.dim:raise ValueError('Unexpected route')
    steps=a.x if a.dim==2 else [x.repeat(2,axis=1) for x in a.x]
    raw,start,prompt,run=timeline(steps,a.run,a.command,a.n,a.missing)
    out=np.full((len(a.run),a.dim,len(METHODS),2),np.nan);counts=np.zeros((len(a.run),a.dim,2),int)
    phases=[0] if init=='carry' else np.unique(a.run)
    for r in phases:
        ix=np.flatnonzero(a.run==r) if r else np.arange(len(a.run))
        include=(run==r) if r else np.ones(len(run),bool)
        loc=start[ix]
        pool,_=reference(raw,include,loc,2*m)
        out[ix,:,-1]=pool[:,:a.dim,0]
        bank={k:reference(raw,include&(prompt==k),loc,m) for k in range(1,2*a.dim+1)}
        for j,key in enumerate(route):
            left=1 if key=='H' else 3
            u,i=bank[left];v,h=bank[left+1]
            counts[ix,j]=np.column_stack([i,h])
            paired=np.where((i==0)[:,None,None],v[:,j],
                     np.where((h==0)[:,None,None],u[:,j],(u[:,j]+v[:,j])/2))
            out[ix,j,:-1]=paired
    return out,counts
