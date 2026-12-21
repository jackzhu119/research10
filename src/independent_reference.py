"""S124. A completely unpaired virtual sign assignment, no schedule."""
import numpy as np
from marginal_reference import Marginal,Pool,normalize

class Independent:
    """Assume iid fair virtual signs only. No real sign arguments.

    For t>0 let M+ be a positive bin's moments (zero if empty).
    Symmetry gives E[(M+ + M-)/2] = E[M+]. The one-sign-only events
    each have mass 2^-t. Correct their combined weight by 2^-t times
    the moment of the all-same-sign buffer, with its own pending rule.
    """
    def __init__(self,capacity,initial):
        self.initial=np.asarray(initial,float)
        self.one=Marginal(2,capacity,initial)
        # The one-bin law starts empty with zero unnormalized expectation.
        self.one.packets=1;self.one.before.fill(0)
        self.all=Pool(capacity,initial)
        self.only=1.
    def moments(self):
        if self.only==1:return self.one.start.copy()
        return self.one.moments()+self.only*self.all.moments()
    def affine(self):return normalize(self.moments(),self.initial)[0]
    def consume(self,x):
        self.one.consume(x);self.one.finish_group()
        self.all.consume(x);self.only*=.5
