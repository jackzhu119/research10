"""S121. Causal normalization with one binary observation per past trial.
A/S/D correspond to axis, sign and axis xor sign (the three 2+2 splits).

In a fresh complete four-trial group, write h_i for the two raw moments of
trial i after physical censoring and the pending convention. If slots i,j
feed a coordinate, its moments are (h_i+h_j)/2 whatever the sign order.
Supplying the axis identifies i,j. Supplying either of the other balanced
bits leaves four possibilities, one slot in each of the two subgroups,
whose averaged moments equal sum(h_i)/4. This is the unconditioned result.
A generic input gives six distinct axis-pair sums. Degenerate inputs such as
identical or one-sample pending histories can of course produce collisions.
No claim is made that the real prior after observing the EEG is uniform.
"""
import numpy as np
from marginal_reference import Marginal,Pool,raw,normalize,valid
PARTITIONS=('axis','sign','diagonal')

def bit(name,labels):
    z=np.asarray(labels)
    if name not in PARTITIONS or not np.isin(z,[1,2,3,4]).all():raise ValueError('Invalid labels or partition')
    a,s=divmod(z.astype(int)-1,2)
    return a if name=='axis' else s if name=='sign' else a^s

class Binary:
    """Use only a prior binary subsequence. consume() has no hidden label input."""
    def __init__(self,route,capacity,initial,name='axis'):
        if route not in ('HH','HV'):raise ValueError('Unknown route')
        if name not in PARTITIONS+('pool',):raise ValueError('No such partition')
        self.route=np.array(['HV'.index(c) for c in route])
        self.initial=np.asarray(initial,dtype=float).copy()
        if raw(self.initial).shape!=(2,2):raise ValueError('Need two coordinate references')
        self.name=name
        self.separate=name in ('axis','pool')
        self.count=[0,0]
        self.by=[Pool(2*capacity,self.initial) if name=='pool' else Marginal(2,capacity,self.initial) for _ in range(2)]
        self.blind=Marginal(4,capacity,self.initial) if not self.separate else None
    def fallback(self):return not self.separate and min(self.count)<2
    def moments(self):
        if self.fallback():return self.blind.moments()
        t=np.stack([s.moments() for s in self.by])
        return t[self.route,np.arange(2)] if self.separate else t.mean(0)
    def affine(self):
        return normalize(self.moments(),self.initial)[0]
    def consume(self,completed,value):
        if value not in (0,1):raise ValueError('Read a single binary value')
        completed=valid(completed,2)
        if self.fallback():self.blind.consume(completed)
        self.by[int(value)].consume(completed)
        self.count[int(value)]+=1

def online(route,capacity,initial,name,packets,values):
    r=Binary(route,capacity,initial,name)
    raw_mom=[];sub=[]
    for x,v in zip(packets,values,strict=True):
        raw_mom.append(r.moments());sub.append(r.fallback())
        r.consume(x,v)
    m=np.stack(raw_mom);params,singular=normalize(m,initial)
    return params,m,np.array(sub),singular
