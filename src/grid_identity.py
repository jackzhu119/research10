"""Label-free consistency checks on redundant keyboard output fields.

Numeric selection and physical display coordinates must not be coerced to
an expected answer. Supply the positive recorded states (one-based).
"""
import numpy as np


def encoding(code,row,column,height,width):
    if not all(type(t)is int and t>0 for t in (height,width)) or height*width>2**31-1:
        raise ValueError('Require positive grid dimensions with a bounded area')
    data=[np.asarray(k)for k in (code,row,column)]
    if (not data[0].size or any(v.ndim!=1 or v.shape!=data[0].shape or
          v.dtype.kind not in 'iu' or v.min()<0 or v.max()>2**31-1 for v in data)):
        raise ValueError('Use three equally long, nonnegative integer state vectors')
    y,r,c=[v.astype(np.int64)for v in data]
    ordinary_row,ordinary_col=divmod(y-1,width)
    alt_row,alt_col=divmod(y,width)
    present=(y>=1)&(y<=height*width)
    space=(r>=1)&(r<=height)&(c>=1)&(c<=width)
    agrees=present&(r==ordinary_row+1)&(c==ordinary_col+1)
    quotient=present&(r==alt_row+1)&(c==alt_col+1)
    mode=('ordinary'if agrees.all()else 'quotient'if quotient.all()else 'mixed_or_missing')
    return dict(mode=mode,valid_code=present,valid_position=space,
          ordinary=agrees,quotient=quotient,inconsistent=~(agrees|quotient),
          coordinate_code=np.where(space,(r-1)*width+c,0))
