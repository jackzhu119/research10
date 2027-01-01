"""Build the optional S779 exact reduction in a temporary folder."""
from pathlib import Path
import ctypes as ct
import numpy as np
import tempfile,subprocess


def build(tmp=None):
    with tempfile.TemporaryDirectory(dir=tmp)as d:
        path=Path(d)/'ordered.so'
        source=Path(__file__).with_name('context_reduce.cpp')
        subprocess.run(['g++','-shared','-fPIC','-std=c++17','-O3','-ffp-contract=off',
                        str(source),'-o',str(path)],check=True)
        lib=ct.CDLL(str(path))
    df=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    di=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    fn=lib.compute;fn.argtypes=[ct.c_int,ct.c_int,df,di,df];fn.restype=ct.c_int64
    def run(s,keys):
        a=np.ascontiguousarray(s,dtype=np.float64)
        y=np.asarray(keys)
        if (a.ndim!=3 or a.shape[0]!=5 or len(a[0])<4 or y.dtype.kind not in 'iu'
           or y.shape!=(len(a[0])-3,) or not np.isfinite(a).all() or y.min()< -1
           or y.max()>=a.shape[-1]):raise ValueError('Mismatched ranks and scores')
        n,k=a.shape[1:]
        out=np.zeros((3,n-3),np.float64)
        count=fn(n,k,a,np.ascontiguousarray(y,dtype=np.int32),out)
        if count!=(n-1)*(n-2)*(n-3)**2:raise ArithmeticError('Triple counter failed')
        return out,count
    return run
