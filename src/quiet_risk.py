"""Quality check of a fixed binary decoder on quiet windows.

Estimate probability the next output will be wrong *given the requested
cue*. Uses no task data from the target session, and cannot tell whether
an unsolicited output is right. Supply genuinely separate calibration
people with paired quiet counts and task error rates. Designed for
retrospective research, never as a safety interlock.
"""
from dataclasses import dataclass
import numpy as np


def binary(v):
    x=np.asarray(v)
    if x.ndim!=1 or not x.size or x.dtype.kind not in 'bui' or not np.isin(x,[0,1]).all():
        raise ValueError('Need a binary vector')
    return x.astype(int)


def disagreement(outputs):
    """The fraction of predictions disagreeing with a left or a right cue."""
    a=binary(outputs)
    if len(a)not in [10,20]:raise ValueError('Expect 10 two-second or 20 one-second predictions')
    m=int(a.sum())
    return np.array([m,len(a)-m],float)/len(a)


def rates(truth,output):
    y=binary(truth)
    z=binary(output)
    if len(y)!=len(z)or set(y)!={0,1}:raise ValueError('Each calibration person needs both cues')
    return np.array([(z[y==j]!=j).mean()for j in [0,1]])


def sigmoid(v):
    return np.exp(-np.logaddexp(0.,-v))


def _fit(x,y):
    """Unpenalized grouped Bernoulli likelihood, equal weights for the rows."""
    if np.linalg.matrix_rank(x)!=x.shape[1]:
        raise ValueError('Calibration design lacks independent information')
    t=np.zeros(x.shape[1])
    for _ in range(60):
        p=sigmoid(x@t)
        h=x.T@((p*(1-p))[:,None]*x)
        if np.linalg.eigvalsh(h)[0]<1e-12:
            raise ValueError('Degenerate calibration or separation')
        step=np.linalg.solve(h,x.T@(y-p))
        t+=step
        if np.max(np.abs(step))<1e-12:
            return t
    raise ValueError('No finite stable calibration fit')


@dataclass(frozen=True)
class ErrorCurve:
    left:float
    right:float
    slope:float

    def __post_init__(self):
        t=np.array([self.left,self.right,self.slope])
        if t.shape!=(3,)or t.dtype.kind not in 'fiu'or not np.isfinite(t).all():
            raise ValueError('Need finite scalar coefficients')

    def predict(self,quiet):
        """Risks in (requested left, requested right) order, not a new decision."""
        return sigmoid([self.left,self.right]+self.slope*(2*disagreement(quiet)-1))

    @classmethod
    def fit(cls,quiet,error,side=True):
        """Each person contributes one bit vector and two observed error rates."""
        a=np.asarray(quiet)
        z=np.asarray(error,dtype=float)
        if (a.ndim!=2 or len(a)<2 or z.shape!=(len(a),2)or not np.isfinite(z).all()
                or z.min()<0 or z.max()>1 or not isinstance(side,bool)):
            raise ValueError('Use matching quiet rows and two task error rates for each person')
        q=np.stack([disagreement(b)for b in a])
        base=np.tile(np.eye(2),(len(a),1))if side else np.ones((2*len(a),1))
        t=_fit(np.column_stack((base,2*q.ravel()-1)),z.ravel())
        return cls(float(t[0]),float(t[-2]),float(t[-1]))


def brier(probability,error):
    """Expected binary loss over actual trials, given a group error rate."""
    p=np.asarray(probability,float);e=np.asarray(error,float)
    if any(not np.isfinite(a).all()or np.any((a<0)|(a>1)) for a in [p,e]):
        raise ValueError('Invalid probabilities')
    return e*(1-p)**2+(1-e)*p**2
