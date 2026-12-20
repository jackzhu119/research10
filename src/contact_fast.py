"""Compiled replica of contact.Contact for offline verification."""
from pathlib import Path
import ctypes,subprocess,tempfile
from functools import lru_cache
import numpy as np

@lru_cache(maxsize=1)
def native():
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'contact.so'
        subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared',str(Path(__file__).with_name('contact.cpp')),
                        '-o',str(path)],check=True)
        lib=ctypes.CDLL(str(path))
    f=lib.online_contact
    d=np.ctypeslib.ndpointer(dtype='float64',flags='C_CONTIGUOUS')
    i=np.ctypeslib.ndpointer(dtype='int64',flags='C_CONTIGUOUS')
    f.argtypes=[ctypes.c_int,ctypes.c_int,i,d,ctypes.c_double,ctypes.c_int,ctypes.c_int,i]
    f.restype=None
    return f

def batch(raw,n,step=.04,feedback=3.,cap=151,geometry='disk'):
    v=np.ascontiguousarray(raw,dtype='d')
    h=np.ascontiguousarray(n,dtype=np.int64)
    if not (v.ndim==2 and v.shape[1] in (1,2) and np.isfinite(v).all() and h.ndim==1 and
            h.sum()==len(v) and (h>0).all() and 0<step<feedback and cap>0):raise ValueError('Invalid input')
    k=['disk','square','wall'].index(geometry)
    y=np.empty((len(h),2),np.int64)
    native()(len(h),v.shape[1],h,v,.5*step/feedback,cap,k,y)
    return y
