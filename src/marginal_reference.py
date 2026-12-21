"""S120. Exact expected moments for virtual balanced addresses.
This module takes completed inputs only. There is no command argument.

For one of w labels a completed packet contributes exactly one whole trial,
chosen uniformly from its w slots. In a partial packet a label may be absent.
Once a full packet exists, both signs of every pair are present. By symmetry
the expected average of their two moments is the moment expectation of a
single sign. No independence between signs within a packet is required.

R[a] is the expected unnormalized sum of the last up to a samples and
their squares. For an appended stream of length n it becomes
R'[a] = suffix(min(a,n)) + R[max(0,a-n)]. If the history contains s<L
samples we must correct R'[L]/L to (sum - last)/s. P[s] and U[s] track
the probability of that event and the corresponding *unnormalized* joint
sum. The conditional pending zero applies to sums and squares alike.
The workspace has O(Ld) entries and each completed trial needs O(Ld+nd)
operations, independent of the number of previous packets. The target is
a conditional mean under random reassignment with packets fixed. Observed
durations can depend on real labels, so this is not timing-based inference.
"""
import numpy as np

def raw(affine):
    a=np.asarray(affine,dtype=float)
    if a.ndim!=2 or a.shape[1]!=2 or not np.isfinite(a).all() or not np.all(a[:,1]>0):
        raise ValueError('Need offset and positive SD per channel')
    return np.column_stack([a[:,0],a[:,1]**2+a[:,0]**2])

def normalize(mom,initial):
    mu=np.asarray(mom)[...,0]
    var=mom[...,1]-mu**2
    if not np.isfinite(var).all():raise ArithmeticError('Invalid second moment')
    bad=var<=0
    return np.stack([np.where(bad,initial[:,0],mu),np.where(bad,initial[:,1],np.sqrt(np.maximum(var,0)))],-1),bad

def valid(x,d):
    x=np.asarray(x,float)
    if x.ndim!=2 or x.shape[1]!=d or len(x)==0 or not np.isfinite(x).all():raise ValueError('Expected a finite completed stream')
    return x

class Marginal:
    """A streaming observer. Read affine before sending the current movement."""
    def __init__(self,width,capacity,initial):
        if width not in (2,4) or int(capacity)!=capacity or capacity<2:raise ValueError('Bad packet or buffer size')
        self.initial=np.asarray(initial,float).copy()
        self.start=raw(self.initial)
        self.d=len(self.start);self.w=width;self.L=int(capacity)
        self.base=np.zeros((self.L+1,self.d,2))
        self.partial=np.zeros((self.L,self.d,2))
        self.p=np.zeros(self.L);self.p[0]=1.
        self.weight=(1/np.arange(1,self.L))[:,None,None]
        self.current=self.start.copy();self.before=self.start.copy()
        self.slot=self.packets=0
        self.clear()
    def clear(self):
        self.rsum=np.zeros_like(self.base)
        self.usum=np.zeros_like(self.partial)
        self.psum=np.zeros_like(self.p)
        self.msum=np.zeros_like(self.before)
    def finish_group(self):
        """At a known boundary, integrate a final short packet without using its unseen labels."""
        if not self.slot:return
        if not self.packets:raise ValueError('At least one complete group must precede a short group')
        remain=self.w-self.slot
        self.base=(self.rsum+remain*self.base)/self.w
        self.partial=(self.usum+remain*self.partial)/self.w
        self.p=(self.psum+remain*self.p)/self.w
        self.before=self.current.copy()
        self.slot=0;self.packets+=1;self.clear()
    def moments(self):return self.current.copy()
    def affine(self):return normalize(self.current,self.initial)[0]
    def consume(self,completed):
        z=valid(completed,self.d)[-self.L:]
        x=np.stack((z,z*z),axis=2)
        n=len(x);L=self.L
        reverse=np.cumsum(x[::-1],axis=0)
        total=reverse[-1]
        self.rsum[1:n+1]+=reverse
        self.rsum[n+1:]+=total+self.base[1:L-n+1]
        est=(total+self.base[L-n])/L
        if n<L and self.p[:L-n].any():
            prob=self.p[:L-n,None,None]
            u=self.partial[:L-n]+prob*total
            self.usum[n:]+=u
            self.psum[n:]+=prob[:,0,0]
            est+=((u-prob*x[-1])*self.weight[n-1:]-u/L).sum(0)
        self.msum+=est
        self.slot+=1
        t=self.slot;w=self.w
        if self.packets:
            self.current=(self.msum+(w-t)*self.before)/w
        else:
            empty=(w-t)*(w-t-1)/(w*(w-1))
            self.current=empty*self.start+(1-empty)*self.msum/t
        if self.slot==w:
            self.base=self.rsum/w;self.partial=self.usum/w;self.p=self.psum/w
            self.before=self.current.copy()
            self.slot=0;self.packets+=1;self.clear()

class Pool:
    def __init__(self,capacity,initial):
        if int(capacity)!=capacity or capacity<2:raise ValueError('Bad pool size')
        self.initial=np.asarray(initial,float).copy();self.start=raw(self.initial)
        self.L=int(capacity);self.d=len(self.start);self.x=np.empty((0,self.d))
    def moments(self):
        if not len(self.x):return self.start.copy()
        a=self.x.copy()
        if len(a)<self.L:a[-1]=0.
        return np.stack([a.mean(0),(a*a).mean(0)],1)
    def affine(self):return normalize(self.moments(),self.initial)[0]
    def consume(self,completed):
        self.x=np.concatenate((self.x,valid(completed,self.d)))[-self.L:].copy()

def prior_states(observer,packets):
    moments=[]
    for a in packets:
        moments.append(observer.moments())
        observer.consume(a)
    return normalize(np.stack(moments),observer.initial)
