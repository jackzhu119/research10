"""C++ evaluation of the same S67 objective as clock_exit.profile."""
import ctypes,subprocess,tempfile
from pathlib import Path
from functools import lru_cache
import numpy as np
from memory_law import AGES

@lru_cache(maxsize=1)
def binary():
    with tempfile.TemporaryDirectory() as d:
        f=Path(d)/'clock.so'
        subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared',str(Path(__file__).with_name('exit_profiles.cpp')),'-o',str(f)],check=True)
        engine=ctypes.CDLL(str(f))
        fn=engine.profile_exit
        fn.lib=engine
    d=lambda t:np.ctypeslib.ndpointer(dtype=t,flags='C_CONTIGUOUS')
    fn.argtypes=[d('float64'),ctypes.c_int,d('int32'),d('int32')]+[ctypes.c_int]*7+[d('float64')]
    fn.restype=ctypes.c_int
    return fn

def fast(a,ages=AGES):
    if not np.array_equal(np.unique(a.run),[1,2]):raise ValueError('Use only ordered warm and calibration runs')
    if not len(ages) or not np.all(np.diff(ages)==1):raise ValueError('Expected contiguous integer ages')
    x=np.ascontiguousarray(np.concatenate(a.x),dtype='d')
    if x.shape[1]!=a.dim or not np.isfinite(x).all():raise ValueError('Bad stream')
    n,y=[np.ascontiguousarray(v,dtype='i') for v in [a.n,a.command]]
    out=np.empty((2,4 if a.dim==2 else 1,len(ages)))
    status=binary()(x,len(x),n,y,len(n),sum(a.run==1),a.dim,a.missing,a.cap,ages[0],ages[-1],out)
    if status!=0 or not np.isfinite(out).all():raise ValueError(f'Bad calibration support ({status})')
    return out
