"""S477 numerical diagnostic. Exact dyadic input and integer reflection.

A sample equals the sum of its signed, base 2**32 digits times a common
binary scale. Acting on the digits and retaining the common denominator
r gives an exact representation of QX. No rounding, sorting or threshold
is used to settle equalities in the sign detector.
"""
import numpy as np


def exact(x, codes):
    """Return transformed signs, the floating rendering, and exact round-trip.

    All arithmetic on the transformed words is signed int64. For r<=64,
    |word|<2**32, |F(word)|<3*r*2**32, |F(F(word))|<9*r*r*2**32
    where F=rQ. A final carry pass computes exact signs without comparing
    rounded waveforms. These are checked against rational arithmetic in tests.
    """
    a=np.asarray(x,dtype=np.float64)
    ids=np.asarray(codes)
    if (a.ndim!=3 or not a.size or ids.shape!=(len(a),) or ids.dtype.kind not in 'iu'
        or not np.isfinite(a).all()):
        raise ValueError('finite event by time by channel matrix and clean integer codes')
    _,count=np.unique(ids,return_counts=True)
    r=int(count[0])
    if not np.all(count==r) or r>64:raise ValueError('balanced repeats up to 64 required')
    p=np.argsort(ids,kind='stable')
    inv=np.argsort(p)
    a=a[p]
    _,exp=np.frexp(np.max(abs(a)))
    shift=int(exp)
    rem=np.ldexp(a,-shift)
    if not np.array_equal(np.ldexp(rem,shift),a):raise ValueError('dynamic range')
    def F(w):
        z=w.reshape(-1,r,*w.shape[1:])
        return (2*z.sum(1,keepdims=True)-r*z).reshape(w.shape)
    numerator=[]
    restored=np.zeros_like(a)
    rendered=np.zeros_like(a,dtype=np.longdouble)
    # The input is binary64. Its finite exponent range terminates the loop.
    while np.any(rem):
        rem=np.ldexp(rem,32)
        word=np.trunc(rem).astype(np.int64)
        rem-=word
        shift-=32
        y=F(word)
        twice=F(y)
        if not np.array_equal(twice,r*r*word):raise ArithmeticError('involution')
        if not np.array_equal(y.reshape(-1,r,*y.shape[1:]).sum(1),
                              r*word.reshape(-1,r,*word.shape[1:]).sum(1)):
            raise ArithmeticError('mean')
        restored+=np.ldexp((twice//(r*r)).astype(float),shift)
        rendered+=np.ldexp(y.astype(np.longdouble),shift)
        numerator.append(y)
    if not np.array_equal(restored,a):raise ArithmeticError('sample recovery')
    carry=np.zeros_like(a[:,1:],dtype=np.int64)
    nonzero=np.zeros_like(carry,dtype=bool)
    for y in reversed(numerator):
        d=(y[:,1:]-y[:,:-1])+carry
        # Python-style Euclidean remainder keeps the lower digits nonnegative.
        nonzero|=(d & ((1<<32)-1))!=0
        carry=d>>32
    greater=(carry>0)|((carry==0)&nonzero)
    return greater[inv],np.asarray(rendered/r,dtype=np.float64)[inv],restored[inv],len(numerator)
