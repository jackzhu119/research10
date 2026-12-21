"""S116. Exact marginalization at the first subsequent movement, with no stop likelihood."""
from dataclasses import dataclass
import numpy as np
from anchored import probabilities

@dataclass(frozen=True)
class Program:
    dimensions:int
    capacity:int
    step:float
    def __post_init__(self):
        if self.dimensions not in (1,2) or self.capacity<2 or not self.step>0:raise ValueError('Bad device')
    @property
    def names(self):return 2*self.dimensions
    @property
    def classes(self):return min(self.names,3)

class Bank:
    """Two per-sign memories. Two-axis control uses HH. H and HH only."""
    def __init__(self,program):
        self.device=program
        self.chunks=[]
        self.fact={}
    def add(self,x):
        x=np.asarray(x,float)
        if x.ndim!=2 or x.shape[1]!=self.device.dimensions or not len(x) or not np.isfinite(x).all():
            raise ValueError('Provide completed packets with the correct column count')
        self.chunks.append(x.copy())
        return len(self.chunks)-1
    def seed(self,prior):
        if not prior:return ((),())
        if len(prior)!=2:raise ValueError('Require both signs')
        return tuple((self.add(np.asarray(a).reshape(-1,self.device.dimensions)),) if len(a) else () for a in prior)
    def update(self,state,k,index):
        if k<1 or k>self.device.names:raise ValueError('Bad address')
        if k>=3:return state
        a=list(state);a[k-1]=a[k-1]+(index,)
        return tuple(a)
    def moments(self,tail):
        if tail not in self.fact:
            m=self.device.capacity
            x=np.concatenate([self.chunks[j] for j in tail])[-m:]
            if len(x)<m:x[-1]=0.
            self.fact[tail]=np.stack([x.mean(0),np.mean(x*x,axis=0)])
        return self.fact[tail]
    def affine(self,state):
        a=[self.moments(h) for h in state if h]
        if not a:raise ValueError('No anchors for H')
        mu,sq=(a[0]+a[1])*.5 if len(a)>1 else a[0]
        if not (sq>mu*mu).all():raise ArithmeticError('Singular affine history')
        return np.array([mu,np.sqrt(sq-mu*mu)])
    def images(self,state,sample):
        if np.shape(sample)!=(self.device.dimensions,) or not np.isfinite(sample).all():
            raise ValueError('One finite control vector required')
        mu,sd=self.affine(state)
        raw=2047.5+self.device.step*(sample-mu)/sd
        return raw,np.floor(np.clip(raw,.05*4095.,.95*4095.))

class Reader:
    """Read the first control sample and integer of the next packet. No later samples accepted."""
    def __init__(self,program,prior,calibration,labels):
        if len(calibration)!=program.names or len(labels)!=program.names:raise ValueError('Bad calibration length')
        self.bank=Bank(program)
        old={self.bank.seed(q) for q in prior}
        if not old:raise ValueError('Need at least one initial hypothesis')
        for x,k in zip(calibration,labels,strict=True):
            i=self.bank.add(x)
            old={self.bank.update(s,k,i) for s in old}
        if any(not (a or b) for a,b in old):raise ValueError('Unanchored H')
        self.live={():old}
        self.time=0
    def observe(self,completed,first,integer):
        b=self.bank;d=b.device
        if np.shape(integer)!=(d.dimensions,) or not np.isfinite(integer).all():
            raise ValueError('Expected a finite displayed vector')
        # A recorded half-screen placeholder cannot match any integer. Never impute it.
        idx=b.add(completed)
        nxt={}
        for order,states in self.live.items():
            for state in states:
                for k in range(1,d.classes+1):
                    c=b.update(state,k,idx)
                    if np.array_equal(b.images(c,first)[1],integer):
                        nxt.setdefault(order+(k,),set()).add(c)
        self.time+=1
        self.live=nxt
        width=d.names
        if not nxt:return np.full((self.time,width),1./width),0
        rows=np.array(sorted(nxt))
        if d.dimensions==1:return probabilities(rows,2,False),len(rows)
        # Retain multiplicities: one HH class 3 represents both nominal labels.
        repeats=2**(rows==3).sum(1)
        return probabilities(np.repeat(rows,repeats,axis=0),4,True),int(repeats.sum())

def local_oracle(program,packets,labels,first,integers):
    """Diagnostic only. Examine separability at the true past state, for empty starts."""
    b=Bank(program);s=b.seed(())
    v=[]
    for i,(x,k) in enumerate(zip(packets,labels,strict=True)):
        idx=b.add(x)
        j=i-program.names
        if j>=0:
            a=[b.update(s,u,idx) for u in range(1,program.classes+1)]
            pars=[b.affine(q).tobytes() for q in a]
            y,z=map(np.array,zip(*(b.images(q,first[j]) for q in a),strict=True))
            t=min(k,3)-1
            v.append([len(set(pars))==len(a),len({tuple(q) for q in y})==len(a),
               len({tuple(q) for q in z})==len(a),np.sum((z==z[t]).all(1))==1,np.array_equal(z[t],integers[j])])
        s=b.update(s,k,idx)
    return np.array(v,int)
