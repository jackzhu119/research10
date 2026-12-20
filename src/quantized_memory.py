"""S81. Necessary interval bounds from unsigned quantization error in signed displacement."""
from dataclasses import dataclass
import numpy as np
from shin_signal import supported

MODES=('pending','ordinary','always')

def candidates(x,ages):
    if not len(x):raise ValueError('Requires observed history')
    t=np.column_stack([x,x*x])
    counts=np.minimum(len(t),ages)
    total=np.cumsum(t[::-1],axis=0)[counts-1]
    # Ordinary sum, remove the very last sample only before full, or at all occupancies.
    correction=t[-1]
    return np.stack([total-(ages>len(x))[:,None]*correction,total,total-correction])/counts[:,None]

def constraints(pred,observed):
    """For each column, intersect |y - g z| <= 1. g=0 is later excluded."""
    if pred.ndim!=2 or pred.shape[0]!=len(observed):raise ValueError('Incompatible data')
    v=abs(pred)
    signed=np.sign(pred)*observed[:,None]
    lo=np.divide(signed-1,v,out=np.full_like(v,-np.inf,dtype=float),where=v>0)
    hi=np.divide(signed+1,v,out=np.full_like(v,np.inf,dtype=float),where=v>0)
    bad=np.any((~np.isfinite(pred))|((v==0)&(abs(observed[:,None])>1)),axis=0)
    lower=lo.max(0,initial=0.)
    upper=hi.min(0,initial=np.inf)
    upper[bad]=-np.inf
    return lower,upper

@dataclass
class Feasible:
    first:int
    lower:np.ndarray
    upper:np.ndarray
    def mask(self):
        return (self.upper>0)&(self.lower<=self.upper)
    def lengths(self):return np.arange(self.first,self.first+len(self.lower))
    def tail(self):return self.first+len(self.lower)-1
    def allowed(self):return self.lengths()[self.mask()]
    def contains(self,m,g):
        if m<self.first or not g>0:return False
        j=min(self.tail(),m)-self.first
        return self.lower[j]<=g<=self.upper[j]
    def format(self):
        entries=self.allowed()
        if not len(entries):return 'empty'
        cuts=np.flatnonzero(np.diff(entries)>1)+1
        def code(s):
            a,b=int(s[0]),int(s[-1])
            if b==self.tail():return str(a)+'+'
            return str(a) if b==a else f'{a}-{b}'
        return ' '.join(code(a) for a in np.split(entries,cuts))

def profile(x,commands,positions):
    if not len(x)==len(commands)==len(positions) or len(x)<2:raise ValueError('Length mismatch')
    last=max(sum(len(a) for a,k in zip(x[:-1],commands[:-1],strict=True) if k==y) for y in (1,2))
    ages=np.arange(2,max(2,last+1)+1)
    history={1:np.empty(0),2:np.empty(0)}
    shape=(len(MODES),len(ages))
    lo=np.zeros(shape);hi=np.full(shape,np.inf)
    steps=0
    for j,(raw,y,p) in enumerate(zip(x,commands,positions,strict=True)):
        if j:
            u,v=supported(raw,p)
            if len(v):
                q=np.mean([candidates(z,ages) for z in history.values() if len(z)],axis=0)
                m=q[...,0].ravel();s2=q[...,1].ravel()-m*m
                sd=np.sqrt(np.where(s2>0,s2,np.nan))
                d=(u[:,None]-m)/sd
                lower,upper=constraints(d,v)
                lo=np.maximum(lo,lower.reshape(shape));hi=np.minimum(hi,upper.reshape(shape))
                steps+=len(v)
        history[y]=np.r_[history[y],raw]
    if not steps:raise ValueError('No supported increments')
    return steps,{k:Feasible(2,lo[i],hi[i]) for i,k in enumerate(MODES)}
