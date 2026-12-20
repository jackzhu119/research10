"""A one-update-at-a-time disk controller. Only the active, normalized signal is consumed."""
from math import isfinite

class Contact:
    """First contact. Codes 1,2 = +X,−X and 3,4 = +Y,−Y. In 1D use 1,2 for the one row.
    None means that the trial is still in progress. Zero means administrative timeout.
    """
    def __init__(self,dimension=2,step=.04,feedback=3.,cap=151,geometry='disk'):
        if dimension not in (1,2) or int(cap)!=cap or cap<=0 or not 0<step<feedback<1e6:
            raise ValueError('Invalid configuration')
        if geometry not in ('disk','square','wall'):raise ValueError('Unknown contact geometry')
        self.dim=dimension;self.cap=int(cap);self.geometry=geometry
        self.scale=.5*step/feedback
        self.state=(0.,)*dimension;self.tick=0;self.result=None
    def push(self,signal):
        if self.result is not None:raise RuntimeError('Trial already ended')
        x=tuple(map(float,signal))
        if len(x)!=self.dim or not all(map(isfinite,x)):raise ValueError('Invalid control signal')
        self.state=tuple(min(.45,max(-.45,s+self.scale*v)) for s,v in zip(self.state,x,strict=True))
        self.tick+=1
        for j,s in enumerate(self.state):
            gap=max(0.,.42-abs(s))
            side=0. if self.dim==1 else max(0.,abs(self.state[1-j])-.25)
            if self.geometry=='wall':side=0.
            contact=gap*gap+side*side<=.05*.05 if self.geometry=='disk' else max(gap,side)<=.05
            if contact:
                self.result=1+2*j+int(s<0)
                break
        if self.tick==self.cap and self.result is None:self.result=0
        return self.result
