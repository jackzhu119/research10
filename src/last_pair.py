"""S132. Exact terminal display tests after interval screening, no known sign history."""
from functools import lru_cache
from pathlib import Path
import subprocess,ctypes,tempfile
import numpy as np
from eviction import UNKNOWN,Box,project

@lru_cache(maxsize=1)
def native():
    with tempfile.TemporaryDirectory() as d:
        target=Path(d)/'last.so'
        subprocess.run(['g++','-O3','-std=c++17','-ffp-contract=off','-fPIC','-shared',
           str(Path(__file__).with_suffix('.cpp')),'-o',str(target)],check=True)
        f=ctypes.CDLL(str(target)).solve_history
    ptr=lambda t:np.ctypeslib.ndpointer(t,flags='C_CONTIGUOUS')
    f.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_double,ctypes.c_int,ptr(np.int64),ptr(np.float64),ptr(np.float64),
                ptr(np.int64),ptr(np.float64),ptr(np.uint64),ptr(np.uint8)]
    f.restype=ctypes.c_int
    return f

def safe_box(x,position,speed,interpolated):
    """Stieger linear interpolants can themselves be integers. Keep only forced vertices.

    The first point and the final finite knot are forced. A nonzero second
    difference above the total rounding allowance (four measurement errors)
    implies a vertex. Stop the screen bound before any possible clipping.
    Every candidate surviving the screen is tested against the whole trajectory.
    """
    obs=np.asarray(position,float)
    if not len(obs) or not np.isfinite(obs[0]):return UNKNOWN
    p=np.flatnonzero(np.isfinite(obs))
    if not len(p) or not np.array_equal(p,np.arange(len(p))):return UNKNOWN
    u=obs[p]
    chosen=np.ones(len(u),bool)
    if interpolated and len(u)>2:chosen[1:-1]=abs(np.diff(u,n=2))>4.e-6
    if np.any(abs(u[chosen]-np.rint(u[chosen]))>1.e-6):return Box(1.,-1.,1.,0.)
    limit=np.flatnonzero((u<=204+1e-6)|(u>=3890-1e-6))
    if len(limit):chosen[limit[0]:]=False
    j=np.nonzero(chosen)[0]
    if not len(j):return UNKNOWN
    d=np.rint(u[j]);k=j+1
    try:return project(k,np.cumsum(x)[j],2*d+2-4095,2*d-4095,speed)
    except ValueError:return UNKNOWN

def solve(packets,observations,L,step,interpolated,screen=True):
    t=len(packets)-2
    if not (1<=t<=25 and len(observations)==2 and 2<=int(L)==L and step>0):raise ValueError('Invalid settings')
    x=np.ascontiguousarray(np.concatenate(packets),dtype=np.float64)
    n=np.array(list(map(len,packets)),dtype=np.int64)
    m=np.array(list(map(len,observations)),dtype=np.int64)
    p=np.ascontiguousarray(np.concatenate(observations),dtype=np.float64)
    if (x.ndim!=1 or p.ndim!=1 or not np.isfinite(x).all() or (n<1).any() or (m<1).any() or
        (m>n[-2:]).any() or (interpolated and not np.array_equal(m,n[-2:]))):raise ValueError('Invalid observation')
    q=[safe_box(a,b,step,interpolated) if screen else UNKNOWN for a,b in zip(packets[-2:],observations,strict=True)]
    features=np.array([[v.lo,v.hi,v.low_sd,v.high_sd] for v in q],float)
    status=np.zeros(1<<t,np.uint8);metrics=np.zeros(11,np.uint64)
    if native()(t,L,step,int(interpolated),n,x,p,m,features,metrics,status):raise ArithmeticError('Search failure')
    results={};allbits=(1<<t)-1
    for i,key in enumerate(['before','after','joint']):
        count,ones,zeros=map(int,metrics[i*3:i*3+3])
        forced=(allbits&~(ones&zeros)) if count else 0
        results[key]=(count,forced,forced&ones)
    return results,status,int(metrics[9])
