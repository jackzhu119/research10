"""Raw positive EEG amplitudes to physical updates, including an explicit empty history."""
from dataclasses import dataclass
import numpy as np
from startup_moments import location_scale
from occupancy import rolling
from memory_boundary import law
from contact_fast import batch

INITIAL_GAIN=.05*np.sqrt(1000./3.)

@dataclass
class Motion:
    active:object
    count:np.ndarray
    mu:np.ndarray
    sd:np.ndarray
    ready:np.ndarray
    empty:np.ndarray
    index:np.ndarray
    z:np.ndarray
    prediction:np.ndarray

def replay(b,initial=INITIAL_GAIN,rule=None):
    if b.missing:raise ValueError('Missing initial updates')
    rep,default=law(b)
    if rule is None:rule=default
    a=b.project(rep)
    mom,count=rolling(a,rule)
    empty=count.max(-1)==0
    mu,sd=location_scale(mom[:,:,1])
    mu[empty]=0.
    sd[empty]=1./initial
    ok=(np.isfinite(sd)&(sd>0)).all(1)
    ix=np.repeat(np.flatnonzero(ok),b.n[ok])
    pred=np.full((len(a.n),2),-1,int)
    z=np.empty((0,a.dim),float)
    if np.any(ok):
        raw=np.concatenate([w for i,w in enumerate(a.x) if ok[i]])
        z=(raw-mu[ix])/sd[ix]
        pred[ok]=batch(z,b.n[ok],feedback=1.5,cap=a.cap)
    return Motion(a,count,mu,sd,ok,empty,ix,z,pred)

def vertical_codes(axis):
    if axis=='LR':return -3,-4
    if axis=='UD':return 1,2
    if axis=='2D':return 3,4
    raise ValueError('Bad axis')

def states(axis,task,empty):
    """Return empty horizontal and vertical masks and the stronger linked-axis constraint."""
    blank=np.zeros(len(empty),bool)
    ex=empty[:,0] if axis!='UD' else blank
    ey=empty[:,-1] if axis!='LR' else blank
    shared=ex&ey&(task=='MI')
    return ex,ey,shared

def impossible(axis,task,empty,command):
    ex,ey,shared=states(axis,task,empty)
    up,_=vertical_codes(axis)
    return (ey&(command==up))|(shared&np.isin(command,[1,2]))
