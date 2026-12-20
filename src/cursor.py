"""Two distinct objects: motion on the display, and interpolation in the released trace."""
import ctypes,subprocess,tempfile
from functools import lru_cache
from pathlib import Path
import numpy as np

@lru_cache(maxsize=1)
def binding():
    with tempfile.TemporaryDirectory() as tmp:
        lib=Path(tmp)/'cursor.so'
        subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(Path(__file__).with_suffix('.cpp')),
                        '-o',str(lib)],check=True)
        obj=ctypes.CDLL(str(lib))
    fn=obj.positions
    x=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    n=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
    fn.argtypes=[x,n,ctypes.c_int,x,x,n]
    fn.restype=None
    return fn

def render(v,n):
    a=np.ascontiguousarray(v,dtype='d')
    steps=np.ascontiguousarray(n,dtype=np.int64)
    if a.ndim!=1 or steps.ndim!=1 or not np.isfinite(a).all() or np.any(steps<=0) or sum(steps)!=len(a):
        raise ValueError('Expect one real coordinate at each step in positive-length trials')
    bounded=np.empty_like(a);observed=np.empty_like(a);ahead=np.empty(len(a),np.int64)
    binding()(a,steps,len(steps),bounded,observed,ahead)
    return bounded,observed,ahead

def reference(v):
    p=np.zeros(len(v))
    x=2047.5
    for k,delta in enumerate(v):
        x=np.clip(x+delta,204.75,3890.25);p[k]=x
    bounded=np.floor(p)
    changed=np.flatnonzero(np.r_[True,np.diff(bounded)!=0])
    times=np.arange(len(p))
    record=np.interp(times,changed,bounded[changed],right=np.nan)
    ahead=np.r_[changed,-1][np.searchsorted(changed,times)]
    return bounded,record,np.where(ahead>=0,ahead-times,-1)
