"""S98. Two-channel initialization with a finite symmetric directional construction.
One 18-update pre-request reference is sufficient. NumPy only.
"""
from dataclasses import dataclass
from math import ceil,sqrt
import numpy as np

@dataclass(frozen=True)
class Relative:
    means:tuple
    scale:float
    n:int
    @classmethod
    def fit(cls,amplitude):
        a=np.asarray(amplitude,float)
        if a.ndim!=2 or a.shape[1]!=2 or len(a)<2 or not np.isfinite(a).all() or np.any(a<0):
            raise ValueError('Need at least two paired finite nonnegative amplitudes')
        m=a.mean(axis=0)
        if (m<=0).any():raise ValueError('A reference channel has no energy')
        q=a/m-1.
        s=np.sqrt(np.sum(q*q)/len(q))
        if not s>0:raise ValueError('No reference variation')
        return cls(tuple(m),float(s),len(a))

    def control(self,amplitude):
        a=np.asarray(amplitude,float)
        if a.ndim<1 or a.shape[-1]!=2 or not np.isfinite(a).all() or np.any(a<0):
            raise ValueError('Need finite nonnegative left and right amplitudes')
        l,r=np.moveaxis(a/self.means,-1,0)
        return np.stack([r-l,2.-l-r],axis=-1)/self.scale

    def constant_input(self,code):
        if code not in (1,2,3,4):raise ValueError('Expected right, left, up or down')
        return np.array([(0.,2.),(2.,0.),(0.,0.),(2.,2.)][code-1])*self.means

    def ticks(self):
        """Centered travel at step 2/(75*s) under S85. Mathematical times, exact ties hit."""
        return max(1,ceil(27.75*self.scale/2.))

    def worst_ticks(self):
        return ceil(27.75*sqrt(2.*(self.n-1))/2.)
