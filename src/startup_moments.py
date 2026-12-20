"""Competing empirical rules for partially occupied cue-specific moments."""
from collections import deque
import numpy as np

METHODS=('ordinary','pending','omitted','oldest','always','pooled')

def entry(x,m):
    """Rows correspond to METHODS except pooled. Unavailable samples advance the clock."""
    if len(x)>m or len(x)==0:raise ValueError('Require a nonempty trailing buffer')
    a=np.asarray(x,float)
    if a.ndim!=1:raise ValueError('One coordinate per call')
    t=np.column_stack([a,a*a])
    ok=np.isfinite(a);n=ok.sum()
    if not n:return np.full((5,2),np.nan)
    total=np.nansum(t,axis=0)
    rows=np.tile(total/n,(5,1))
    if ok[-1]:rows[4]=(total-t[-1])/n
    if len(a)<m:
        rows[1]=rows[4]
        if ok[-1]:rows[2]=(total-t[-1])/(n-1) if n>1 else np.nan
        if ok[0]:rows[3]=(total-t[0])/n
    return rows

class Buffer:
    def __init__(self,m):
        self.m=m
        self.by=[deque(maxlen=m) for _ in range(2)]
        self.pool=deque(maxlen=2*m)
    def update(self,k,x):
        if k not in (1,2) or len(x)==0:raise ValueError('Bad observed cue or empty vector')
        self.by[k-1].extend(x)
        self.pool.extend(x)
    def size(self):return np.array(list(map(len,self.by)))
    def mean(self):
        a=[entry(x,self.m) for x in self.by if x]
        out=np.full((len(METHODS),2),np.nan)
        if a:
            out[:-1]=np.mean(a,axis=0)
        if self.pool:
            x=np.array(self.pool)
            u=x[np.isfinite(x)]
            if len(u):out[-1]=[u.mean(),(u*u).mean()]
        return out

def location_scale(moments):
    mu,ss=np.moveaxis(moments,-1,0)
    v=ss-mu*mu
    return mu,np.sqrt(np.where(v>0,v,np.nan))
