"""S596. Training-only correction for a fixed additive flash-position term.

Scores here are from a frozen classifier, including its calibration scores.
Assume complete calibration commands with a common number of positives.
With command i, slot r, true binary flash role Y and a fixed coefficient,

    S_ir = command_i + position_r + beta * Y_ir + error_ir.

Regress differences from slot means on the corresponding differences of
Y. Since all row sums of Y are the same, those differences are also
orthogonal to any command intercept. The fitted position is identifiable
up to a shared constant. For a new command, subtract the fitted position
vector, then sum the corrected scores over occurrences of each option.
Equal exposure removes any shared constant. A shorter prefix can be read
without any other held-out commands, even with a different display table.

For any real common vector b, beta(S+b,Y)=beta(S,Y), and the fitted
position shifts by b. Applying this correction to test+b is therefore
identical in real arithmetic to correcting test. This cancellation needs
neither the model above to be correct nor the same incidence for each
command. It DOES require the additive term to be shared by calibration
and deployment at corresponding slots. Ordinary slot centering has this
invariance too, but can subtract true signal at nonuniform prevalence.
In the noiseless model above, this estimator preserves the class contrast.

No claim of removing drift, changes of order, prompt or command-specific
bias, feature leakage, or of improving the underlying EEG. Keep protected
and unmodified results. This module never consumes a test answer key.
"""
from dataclasses import dataclass
from pathlib import Path
import argparse
import numpy as np


def _array(t,name):
    v=np.asarray(t)
    if v.dtype.kind not in 'buif' or not np.isfinite(v).all():
        raise ValueError(name+' needs real finite entries')
    return v.astype(float)


def _frozen(a):
    v=_array(a,'offset').copy()
    if v.ndim!=1 or not len(v):raise ValueError('one offset per slot')
    v.setflags(write=False)
    return v


@dataclass(frozen=True)
class RankGuard:
    offset:np.ndarray
    beta:float

    def __post_init__(self):
        object.__setattr__(self,'offset',_frozen(self.offset))
        if np.ndim(self.beta) or not np.isfinite(float(self.beta)):
            raise ValueError('finite coefficient required')

    @classmethod
    def fit(cls,calibration,flags):
        s=_array(calibration,'calibration scores')
        y=_array(flags,'calibration flags')
        if s.ndim!=2 or min(s.shape)<2 or s.shape!=y.shape:
            raise ValueError('two or more complete calibration commands x slots')
        if not np.isin(y,[0,1]).all() or np.ptp(y.sum(1)):
            raise ValueError('binary flags with fixed count per command')
        v=y.mean(0)
        e=y-v
        d=(e*e).sum()
        if not d>0:raise ValueError('class effect unidentified at fixed position')
        m=s.mean(0)
        beta=float((e*(s-m)).sum()/d)
        return cls(m-beta*v,beta)

    def apply(self,scores):
        s=_array(scores,'new scores')
        if s.ndim not in (1,2) or s.size==0 or s.shape[-1]>len(self.offset):
            raise ValueError('one complete command or aligned prefix per row')
        z=s-self.offset[:s.shape[-1]]
        if not np.isfinite(z).all():raise ValueError('nonfinite corrected scores')
        return z

    def votes(self,scores,layout):
        z=self.apply(scores)
        a=_array(layout,'incidence')
        if a.ndim not in (2,3) or a.shape[-2]!=z.shape[-1] or a.shape[-1]<2:
            raise ValueError('one slot x candidate matrix per command or shared')
        if a.ndim==3 and (z.ndim!=2 or len(a)!=len(z)):
            raise ValueError('layout batch mismatch')
        if not np.isin(a,[0,1]).all():raise ValueError('binary incidence required')
        n=a.sum(-2)
        if n.min()<1 or np.any(np.ptp(n,axis=-1)):raise ValueError('unequal exposures')
        v=(z[...,None]*a).sum(-2)
        if not np.isfinite(v).all():raise ValueError('nonfinite option scores')
        return v


def process(path,destination):
    with np.load(path,allow_pickle=False)as a:
        required={'cal_scores','cal_flags','scores','layout'}
        if set(a.files)!=required:raise ValueError('expected exactly '+str(sorted(required)))
        model=RankGuard.fit(a['cal_scores'],a['cal_flags'])
        z=model.apply(a['scores'])
        v=model.votes(a['scores'],a['layout'])
    with Path(destination).open('xb')as f:
        np.savez_compressed(f,offset=model.offset,beta=model.beta,corrected=z,votes=v)


if __name__=='__main__':
    p=argparse.ArgumentParser(description='Offline correction. NPZ in, NPZ out. No test truth.')
    p.add_argument('input');p.add_argument('output')
    a=p.parse_args()
    process(a.input,a.output)
