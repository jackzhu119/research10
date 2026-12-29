"""S594. Independent finite-precision coding in the existing EDF numeric fields.

A header already reserves 8 ASCII characters each for the physical low
and high of every sensor. Choose outward limits without shrinking the
span, use signed codes -32767..32767 and nearest rounding. Each row then
depends only on its own samples. No claim of lossless compression.

The input is the original physical record. Once a coarse code is written,
rescaling that code will not recover discarded signal information.
"""
import argparse
import json
from pathlib import Path
import numpy as np


def outward(value,high):
    """Largest feasible decimal precision, directed away from the data."""
    if not np.isfinite(value):raise ValueError('Nonfinite limit')
    # EDF fixed-point, no silent loss of significant integer digits.
    for places in range(7,-1,-1):
        base=10**places
        k=(np.ceil(value*base)if high else np.floor(value*base))
        if not np.isfinite(k):continue
        s=f'{k/base:.{places}f}'
        if '.' in s:s=s.rstrip('0').rstrip('.')
        if s=='-0':s='0'
        if len(s)<=8 and ((high and float(s)>=value)or (not high and float(s)<=value)):
            return s
    raise ValueError('Choose a suitable physical unit for the EDF limits')


def limits(x,shared=False):
    if x.ndim!=2 or min(x.shape)<1 or not np.isfinite(x).all():
        raise ValueError('Expected channels x samples in one physical unit')
    a=x.min(1);b=x.max(1)
    if shared:a[:]=a.min();b[:]=b.max()
    # A constant channel is represented symmetrically if possible.
    flat=a==b
    a[flat]-=1.;b[flat]+=1.
    return tuple([outward(v,high)for v in y]for y,high in ((a,False),(b,True)))


def encode(raw,shared=False,nearest=True):
    x=np.asarray(raw)
    if x.dtype.kind not in 'iuf':raise ValueError('Real numeric values required')
    x=x.astype(float,copy=False)
    low,high=limits(x,shared)
    a=np.asarray(low,float)[:,None];b=np.asarray(high,float)[:,None]
    if (a>=b).any()or (x<a).any()or (x>b).any():raise ValueError('Overflow')
    d=(x-a)*(65534./(b-a))-32767.
    code=np.rint(d) if nearest else np.trunc(d)
    if abs(code).max()>32767:raise ValueError('Digital value outside limits')
    return code.astype('<i2'),low,high


def decode(code,low,high):
    x=np.asarray(code)
    a=np.asarray(low,float)[:,None];b=np.asarray(high,float)[:,None]
    if x.ndim!=2 or x.shape[0]!=len(a)or len(a)!=len(b)or x.dtype.kind not in 'iu':
        raise ValueError('Invalid counts or metadata')
    if (a>=b).any()or not np.isfinite(b-a).all()or x.min() < -32767 or x.max()>32767:
        raise ValueError('Counts or scales out of bounds')
    return a+(x.astype(float)+32767.)*((b-a)/65534.)


def audit(raw):
    x=np.asarray(raw,dtype=float)
    d,a,b=encode(x)
    y=decode(d,a,b)
    step=(np.array(b,float)-np.array(a,float))/65534
    _,lo,hi=encode(x,shared=True)
    pooled=(float(hi[0])-float(lo[0]))/65534
    residual=np.max(abs(y-x),axis=1)
    return dict(shared_step=pooled,independent_steps=step.tolist(),
        max_error=residual.tolist(),shared_to_independent=(pooled/step).tolist())


def main():
    p=argparse.ArgumentParser(description='Measure coding precision from original physical samples')
    p.add_argument('npy',type=Path,help='numeric channels-by-samples NumPy array in a common physical unit')
    opt=p.parse_args()
    print(json.dumps(audit(np.load(opt.npy,allow_pickle=False))))


if __name__=='__main__':main()
