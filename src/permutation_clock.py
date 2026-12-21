"""Exact compatibility of clock prefixes under alternative prompt histories."""
from functools import lru_cache
from pathlib import Path
from itertools import permutations
import ctypes,subprocess,tempfile
import numpy as np

@lru_cache(maxsize=1)
def native():
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'permutation.so'
        subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(Path(__file__).with_suffix('.cpp')),
                         '-o',str(path)],check=True)
        lib=ctypes.CDLL(str(path))
    f=lib.inconsistent
    x=np.ctypeslib.ndpointer(dtype='float64',flags='C_CONTIGUOUS')
    q=np.ctypeslib.ndpointer(dtype='int64',flags='C_CONTIGUOUS')
    f.argtypes=[ctypes.c_int]*9+[q,x,x,q,q]
    f.restype=None
    return f

class Clocks:
    def __init__(self,packets,route,initial,capacity=750,cap=151):
        self.route=route;self.dim=len(route);self.cap=cap;self.capacity=capacity
        if route not in ('H','HH','HV') or not 1<=capacity<=100000 or not 1<=cap<=10000:raise ValueError('Bad program')
        self.raw=np.ascontiguousarray(np.concatenate(packets),float)
        self.n=np.ascontiguousarray(list(map(len,packets)),np.int64)
        self.initial=np.ascontiguousarray(initial[:self.dim],float)
        if (self.raw.shape!=(self.n.sum(),self.dim) or not np.isfinite(self.raw).all() or
            not np.all((self.n>0)&(self.n<=cap)) or self.initial.shape!=(self.dim,2) or
            not np.isfinite(self.initial).all() or self.initial[:,1].min()<=0):
            raise ValueError('Invalid clocks, packets or entry affine')
    def mismatch(self,orders,first=0,stop=None,fixed=False):
        if stop is None:stop=len(self.n)
        cmd=np.ascontiguousarray(orders,dtype=np.int64)
        if (cmd.ndim!=2 or cmd.shape[1]!=len(self.n) or not np.array_equal(orders,cmd)
            or not 0<=first<stop<=len(self.n) or not np.all((cmd>0)&(cmd<=2*self.dim))):
            raise ValueError('Give one candidate command row per solution')
        result=np.empty(len(cmd),np.int64)
        native()(len(self.n),self.dim,int(self.route=='HV'),self.cap,self.capacity,first,stop,
                 int(fixed),len(cmd),self.n,self.raw,self.initial,cmd,result)
        return result

@lru_cache(maxsize=3)
def permutations_for(route):
    order=np.array(list(permutations(range(1,2*len(route)+1))))
    classes=np.minimum(order,3) if route=='HH' else order
    unique,ix=np.unique(classes,return_inverse=True,axis=0)
    return order,ix,len(unique)

def compare(clock,observed,start):
    """The labels inside the masked interval are replaced before simulation."""
    orders,classes,nclasses=permutations_for(clock.route)
    width=orders.shape[1];stop=start+width
    cand=np.repeat(np.asarray(observed)[None,:],len(orders),axis=0)
    cand[:,start:stop]=orders
    until=clock.mismatch(cand,start)
    fixed=clock.mismatch(cand,start,fixed=True)
    assert np.ptp(fixed)==0
    assert np.ptp((until==start).astype(int))==0
    if clock.route=='HH':
        sorted_by_class=until[np.argsort(classes)].reshape(nclasses,2)
        assert np.all(sorted_by_class[:,0]==sorted_by_class[:,1])
    return orders,classes,until
