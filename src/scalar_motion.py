"""Recover a two-contact map from anonymous sensor streams and scalar motion."""
from dataclasses import dataclass
import numpy as np
from scipy.stats import rankdata

def normalized(v):
    z=rankdata(v,axis=0)
    z-=z.mean(axis=0)
    sd=np.sqrt((z*z).sum(0))
    return np.divide(z,sd,out=np.zeros_like(z),where=sd>0)

def alternatives(p):
    if p.shape[-1]!=2:raise ValueError('Need two inputs')
    x,y=p.T
    return np.column_stack((np.maximum(abs(x),abs(y)),(abs(x)+abs(y))/np.sqrt(2),np.hypot(x,y)))

@dataclass
class Plane:
    sites:tuple
    basis:int
    values:np.ndarray
    coef:np.ndarray
    def matrix(self):
        w=np.zeros((2,len(self.coef)))
        w[:,list(self.sites)]=np.array([[-1,1],[-1,-1]])/np.sqrt(2) if self.basis==1 else np.eye(2)
        return w

def discover(rows):
    xs=[];ys=[]
    for x,y in rows:
        assert len(x)==len(y) and x.ndim==2 and y.ndim==1
        assert np.all(np.isfinite(x)) and np.all(np.isfinite(y)) and np.all(y>=0)
        xs.append(normalized(abs(x)));ys.append(normalized(y))
    co=np.linalg.lstsq(np.vstack(xs),np.concatenate(ys),rcond=None)[0]
    top=tuple(sorted(np.argsort(-co,kind='stable')[:2]))
    scores=np.mean([t@normalized(alternatives(x[:,top])) for t,(x,_) in zip(ys,rows,strict=True)],axis=0)
    return Plane(top,int(np.argmax(scores[:2])),scores,co)

def measure(series,model):
    metrics=[]
    for d,obs in series:
        truth=normalized(obs)
        z=np.stack([truth@normalized(alternatives(x[:,model.sites])) for x in d])
        metrics.append(np.stack([z[0],z[0]-z[1:].mean(0)]))
    return np.mean(metrics,axis=0)
