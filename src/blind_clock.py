"""Forward adaptive replay without prompts. Needs no attained code or score.
affine() is frozen before each input packet. complete() accepts a closed
active stream only after the real clock is available. Bias = -mu / sd.
"""
from functools import lru_cache
from pathlib import Path
import numpy as np
import ctypes,subprocess,tempfile
from order_unknown import options
from native_signal import DEFAULT

@lru_cache(maxsize=1)
def library():
    with tempfile.TemporaryDirectory() as td:
        file=Path(td)/'anonymous.so'
        subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(Path(__file__).with_suffix('.cpp')),
                        '-o',str(file)],check=True)
        lib=ctypes.CDLL(str(file))
    ptr=lambda k:np.ctypeslib.ndpointer(dtype=k,flags='C_CONTIGUOUS')
    lib.affines.argtypes=[ctypes.c_int]*5+[ptr('int64'),ptr('float64'),ptr('int8'),ptr('float64'),ptr('float64')]
    lib.affines.restype=None
    lib.emit.argtypes=[ctypes.c_int]*4+[ptr('float64'),ptr('float64'),ptr('int64')]
    lib.emit.restype=None
    return lib

def emit(states,stream,cap=151):
    z=np.ascontiguousarray(states,float);x=np.ascontiguousarray(stream,float)
    if (x.ndim!=2 or x.shape[1] not in (1,2) or len(x)<1 or not np.isfinite(x).all() or
        z.ndim!=3 or z.shape[1:]!=(x.shape[1],2)):raise ValueError('Bad signals or affines')
    out=np.empty((len(z),2),np.int64)
    library().emit(len(z),x.shape[1],len(x),cap,x,z,out)
    return out

def condition(states):
    if not len(states) or not np.all(states[:,:,1]>0):return None
    gain=1./states[:,:,1]
    return np.column_stack([(states[:,:,0]*gain).mean(0)/gain.mean(0),1./gain.mean(0)])

class Blind:
    """Uniform balanced order filter with exact censored first-contact observations."""
    def __init__(self,route,initial=DEFAULT,age=750,cap=151):
        self.d=len(route);self.route=route;self.width=2*self.d
        if not route in ('H','HV','HH') or not 1<=cap<=10000 or not 1<=age<=100000:raise ValueError('Bad route or duration')
        self.initial=np.ascontiguousarray(initial[:self.d],float).copy()
        if self.initial.shape!=(self.d,2) or not np.isfinite(self.initial).all() or np.any(self.initial[:,1]<=0):
            raise ValueError('Bad affine')
        self.age=age;self.cap=cap
        self.orders=options(route,True).astype('i1')
        self.values=np.empty((0,self.d));self.n=[]
        self._states=None
    def states(self):
        if self._states is None:
            out=np.empty((len(self.orders),self.d,2),float)
            n=np.array(self.n,np.int64)
            seen=np.ascontiguousarray(self.orders[:,:len(n)],'i1')
            if seen.shape!=(len(out),len(n)):raise ValueError('Incomplete prior')
            library().affines(len(n),self.d,int(self.route=='HV'),self.age,len(out),
                              n,self.values,seen,self.initial,out)
            out.flags.writeable=False
            self._states=out
        return self._states
    def pooled(self):
        if not len(self.values):return self.initial.copy()
        x=self.values[-2*self.age:]
        sd=x.std(0)
        return np.column_stack([x.mean(0),sd]) if (sd>0).all() else self.initial.copy()
    def affine(self):
        a=condition(self.states())
        return self.pooled() if a is None else a
    def complete(self,observed):
        """Update from past duration alone. Return votes *before* the elimination."""
        x=np.ascontiguousarray(observed,float)
        if not 1<=len(x)<=self.cap or x.shape!=(len(x),self.d):raise ValueError('Bad active stream')
        votes=emit(self.states(),x,self.cap)
        accepted=votes[:,1]==len(x)
        remain=self.orders[accepted]
        self.values=np.concatenate([self.values,x]);self.n.append(len(x))
        if len(self.n)%self.width==0:
            extra=options(self.route,False).astype('i1')
            remain=np.concatenate([np.repeat(remain,len(extra),axis=0),np.tile(extra,(len(remain),1))],axis=1)
        self.orders=remain;self._states=None
        return votes
