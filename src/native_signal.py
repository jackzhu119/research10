"""NumPy reference for mean-corrected 1 kHz, 40 ms update BCI signals.
This standalone path never uses a participant's outcome or screen history.
"""
from collections import deque
import numpy as np

NEIGHBORS={
    'C3':('C1','C5','CP3','FC3'),'C4':('C2','C6','CP4','FC4'),
    'P3':('P1','P5','CP3','PO3'),'P4':('P2','P6','CP4','PO4'),
    'PZ':('P1','P2','CPZ','POZ'),'POZ':('PO3','PO4','PZ','OZ')
}
DEFAULT=np.array([[0.,np.sqrt(1.2)],[0.,np.sqrt(1.2)]])
def laplacians(eeg,labels,layout=NEIGHBORS):
    data=np.asarray(eeg,float)
    labels=[x.upper() for x in labels]
    if data.ndim!=2 or data.shape[1]!=len(labels) or len(set(labels))!=len(labels):
        raise ValueError('Need samples by unique electrode names')
    ref={x:data[:,j] for j,x in enumerate(labels)}
    return np.column_stack([ref[k]-np.mean([ref[x] for x in neighbors],axis=0)
                              for k,neighbors in layout.items()])

def spectrum(windows,correction='mean'):
    """Burg order 16 with 15 midpoint samples of the 10.5–13.5 Hz bin."""
    a=np.asarray(windows,float)
    if a.shape[-1]!=160 or not np.isfinite(a).all():raise ValueError('Require finite 160-sample windows')
    x=a.reshape(-1,160)
    if correction in ('mean','linear'):x=x-x.mean(1,keepdims=True)
    elif correction!='none':raise ValueError('Unknown detrending type')
    if correction=='linear':
        t=np.arange(160)-79.5
        x-=(x@t)[:,None]*t/(t@t)
    dot=lambda x,y:np.einsum('ij,ij->i',x,y)
    energy=dot(x,x)/160.
    forward=backward=x
    coeff=np.ones((len(x),17))
    coeff[:,1:]=0.
    for j in range(1,17):
        f=forward[:,1:];b=backward[:,:-1]
        den=dot(f,f)+dot(b,b)
        if np.any(den<=0):raise ValueError('Degenerate Burg history')
        r=-2*dot(f,b)/den
        energy*=1-r*r
        coeff[:,:j+1]+=r[:,None]*coeff[:,j::-1]
        if j<16:forward,backward=f+r[:,None]*b,b+r[:,None]*f
    z=np.exp(-2j*np.pi*np.arange(17)[:,None]*np.linspace(10.6,13.4,15)/1000.)
    magnitude=abs(coeff@z)**2
    result=energy*np.mean(1/magnitude,axis=1)*.006
    return result.reshape(a.shape[:-1])

def amplitudes(samples,end,correction='mean',chunk=256):
    """End is the first excluded sample of each signal window."""
    x=np.asarray(samples,float)
    end=np.asarray(end)
    if (x.ndim!=2 or end.ndim!=1 or not np.issubdtype(end.dtype,np.integer) or
        np.any(end<160) or np.any(end>len(x)) or len(end)==0):
        raise ValueError('Window end outside recording')
    windows=np.lib.stride_tricks.sliding_window_view(x,160,axis=0)
    return np.concatenate([np.sqrt(spectrum(windows[end[i:i+chunk]-160],correction))
                            for i in range(0,len(end),chunk)])

class History:
    """One dimensional, balanced over one or two available prompt buffers."""
    def __init__(self,initial=DEFAULT[0],length=750):
        self.initial=tuple(initial)
        self.length=length
        self.samples=[deque(maxlen=length),deque(maxlen=length)]
    def observe(self,prompt,values):
        if prompt not in (0,1) or not len(values):raise ValueError('Require valid prompt and samples')
        self.samples[prompt].extend(values)
    def occupied(self):return any(len(x) for x in self.samples)
    def affine(self):
        m=[]
        for tail in self.samples:
            if not tail:continue
            x=np.array(tail,float)
            if len(x)<self.length:x[-1]=0.
            m.append((x.mean(),(x@x)/len(x)))
        if not m:return self.initial
        first,second=np.mean(m,axis=0)
        sd2=second-first*first
        if sd2<=0:return (first,np.nan)
        return first,np.sqrt(sd2)
    def seed(self,other):
        for a,b in zip(self.samples,other.samples,strict=True):a.extend(b)

class Axes:
    """Online reference. Consume raw active components, then the completed command."""
    def __init__(self,initial=DEFAULT,route='HV',length=750):
        if route not in ('H','HV','HH','VH','VV'):raise ValueError('Unknown routing')
        self.route=tuple('HV'.index(j) for j in route)
        self.memory=[History(initial[j],length) for j in range(len(route))]
    def seed(self,other):
        for a,b in zip(self.memory,other.memory,strict=True):a.seed(b)
    def affine(self):
        return np.array([h.affine() for h in self.memory])
    def empty(self):
        return tuple(not h.occupied() for h in self.memory)
    def consume(self,command,raw):
        axis,sign=divmod(int(command)-1,2)
        if axis not in range(len(self.memory)) or raw.shape[1]!=len(self.memory):raise ValueError('Bad input dimension')
        for j,k in enumerate(self.route):
            if k==axis:self.memory[j].observe(sign,raw[:,j])

def project(amp,program):
    c3,c4,p3,p4,pz,poz=np.asarray(amp).T
    mx=c4-c3;my=-(c4+c3)
    ox=p3-p4;oy=-(pz+poz)
    x,y={'MI':(mx,my),'OSA':(ox,oy),'MIOSA1':(mx,oy),'MIOSA2':(ox,my),
         'MIOSA':(mx+ox,my+oy)}[program]
    return np.column_stack([x,y])

def simulate(x,affine,cap=151):
    """First contact in 4095 display units. No result or expected end is given."""
    n=x.shape[1];q=np.asarray(affine,float)
    if n not in (1,2) or q.shape!=(n,2):raise ValueError('Invalid axes')
    if not np.all(q[:,1]>0):return -1,-1
    v=(x-q[:,0])*54.6/q[:,1]
    a=b=0.
    def touching(radial,lateral):
        dr=max(0.,1719.9-abs(radial));dc=max(0.,abs(lateral)-1023.75)
        return dr*dr+dc*dc<=204.75**2
    for tick,w in enumerate(v,1):
        a=min(1842.75,max(-1842.75,a+w[0]))
        if n==2:b=min(1842.75,max(-1842.75,b+w[1]))
        if touching(a,b):return (1 if a>0 else 2),tick
        if n==2 and touching(b,a):return (3 if b>0 else 4),tick
        if tick==cap:return 0,tick
    return -1,-1
