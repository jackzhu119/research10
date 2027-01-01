"""Pre-flash gaze controls on physical row/column grids.

All fitting uses the receiver's calibration observations. Do not pass
test targets to the calibration routine. Missing coordinates yield a tie
across the entire grid. Scores are relative evidence, not probabilities.
"""
from dataclasses import dataclass
import numpy as np
from sklearn.covariance import oas


def position(stream,use_flag=True):
    """Median XY over both eyes in an already delimited native interval."""
    v=np.asarray(stream)
    if (v.ndim!=3 or v.shape[:2]!=(2,4) or not v.shape[-1] or v.dtype.kind not in 'ifu'
        or type(use_flag)is not bool):
        raise ValueError("Require both eyes by [flag, X, Y, pupil] by samples")
    a=v.transpose(0,2,1).reshape(-1,4)
    ok=((a[:,1:3]>=0)&(a[:,1:3]<=1)).all(1)&(a[:,3]>0)&np.isfinite(a[:,1:]).all(1)
    if use_flag:ok&=a[:,0]==1
    return np.median(a[ok,1:3],axis=0)if ok.any()else np.full(2,np.nan)


def table(rows,columns):
    if any(type(t)is not int or t<2 for t in (rows,columns)):
        raise ValueError("Expected a physical grid with at least two rows and columns")
    z=np.arange(rows*columns)
    return np.column_stack((np.ones(len(z)),z%columns,z//columns))


def coords(points):
    u=np.asarray(points)
    if (u.ndim!=2 or u.shape[1]!=2 or not len(u) or u.dtype.kind not in 'fiu' or
        np.isinf(u).any()or np.any(np.isnan(u[:,0])!=np.isnan(u[:,1])) or
        np.any((u>1)|(u<0))):
        raise ValueError("Use finite screen coordinates or pairs of NaNs")
    return u.astype(float)


@dataclass(frozen=True)
class Screen:
    centers:np.ndarray
    precision:np.ndarray

    @classmethod
    def fit(cls,rows,columns,answer,during,before):
        design=table(rows,columns)
        x=coords(during);u=coords(before)
        y=np.asarray(answer)
        if (y.shape!=(len(x),)or y.dtype.kind not in 'iu'or (y<0).any()or
                (y>=len(design)).any()or len(x)!=len(u)):
            raise ValueError("Invalid calibration positions")
        keep=np.isfinite(x[:,0])
        transform,_,rank,_=np.linalg.lstsq(design[y[keep]],x[keep],rcond=None)
        if rank!=3:raise ValueError("Cannot identify a two-dimensional calibration")
        centers=design@transform
        valid=np.isfinite(u[:,0])
        if valid.sum()<2:raise ValueError("Too few pre-flash calibration coordinates")
        e=u[valid]-centers[y[valid]]
        cov,_=oas(e,assume_centered=True)
        if np.linalg.eigvalsh(cov).min()<=0:raise ValueError("Singular error distribution")
        return cls(centers,np.linalg.inv(cov))

    def scores(self,points):
        x=coords(points)
        v=x[:,None,:]-self.centers
        q=-.5*((v@self.precision)*v).sum(2)
        q[~np.isfinite(x[:,0])]=0.
        if not np.isfinite(q).all():raise ValueError("Invalid calibration")
        return q
