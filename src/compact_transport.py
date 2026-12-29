"""S583. Unlabelled paired margin transport after known channel failure.

At calibration, retain 20 intact, unlabelled task covariances and their scores.
For each failure branch a single fitted shift is the arithmetic average of
the masked-minus-intact margin over those same requests. This is the unique
least-squares constant on the calibration block. There is no guarantee on
future data, true classification or signal-level reconstruction.
"""
import numpy as np
from rest_mdm import (MOTOR,Conditional,measured,normalize,score,subset)


def fit_shift(masked,teacher):
    a=np.asarray(masked,float);b=np.asarray(teacher,float)
    if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=20 or not np.isfinite(a-b).all():
        raise ValueError('20 matching intact and simulated margins per fold')
    return (a-b).mean(1)


class Compact:
    """Intact calibration features only at construction. Measured data only later."""
    def __init__(self,reference,inv,scale,bias,missing):
        c=np.asarray(reference)
        if c.shape!=(20,6,6) or missing not in MOTOR:
            raise ValueError('expected 20 intact seven-channel covariances and one named loss')
        self.P=subset(MOTOR,[n for n in MOTOR if n!=missing])
        self.lift=Conditional.from_reference(self.P,c.mean(0))
        self.inv=inv;self.scale=scale;self.bias=bias
        teacher=score(c,inv,scale)-bias[:,None]
        small=measured(c,self.P)
        self.correction=fit_shift(self.raw(small),teacher)

    def raw(self,x):
        return score(normalize(self.lift.lift(x)),self.inv,self.scale)-self.bias[:,None]

    def predict(self,x):
        return self.raw(x)-self.correction[:,None]
