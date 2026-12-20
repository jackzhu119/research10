"""Euler decomposition and a finite-band intervention on a fixed analytic estimator."""
import ctypes,tempfile,subprocess
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.fft import dct
CUTS=np.array([0.,8.,10.5,13.5,16.,32.,64.,125.])
NAMES=['sub8','lower_alpha','nominal','upper_alpha','beta','low_high','high','ultra']

@lru_cache(maxsize=1)
def native():
    with tempfile.TemporaryDirectory() as d:
        f=Path(d)/'derivative.so'
        subprocess.run(['g++','-O3','-fPIC','-std=c++17','-shared',str(Path(__file__).with_name('burg_grad.cpp')),'-o',str(f)],check=True)
        lib=ctypes.CDLL(str(f))
        fn=lib.averaged
        fn.library=lib
    a=np.ctypeslib.ndpointer(dtype='float64',flags='C_CONTIGUOUS')
    fn.argtypes=[ctypes.c_int]*3+[a,a,a];fn.restype=None
    return fn

def amplitude(x,need_grad=True):
    a=np.ascontiguousarray(x,dtype='d')
    if a.ndim<1 or a.shape[-1]<160 or (a.shape[-1]-160)%40:raise ValueError('Expected aligned 160-sample frames')
    n=(a.shape[-1]-160)//40+1
    if not np.isfinite(a).all():raise ValueError('Invalid input')
    out=np.empty(a.shape[:-1]);g=np.empty_like(a)
    native()(out.size,n,int(need_grad),a,out,g)
    if not np.isfinite(out).all() or not (out>0).all():raise ValueError('Degenerate estimate')
    if need_grad and not np.isfinite(g).all():raise ValueError('Invalid gradient')
    return (out,g) if need_grad else out

def terms(x,g,basis):
    n=x.shape[-1]
    if basis=='fourier':
        h=np.fft.rfft(x,axis=-1);d=np.fft.rfft(g,axis=-1)
        f=np.fft.rfftfreq(n,.001)
        product=(h.conj()*d).real*(2/n)
        product[...,0]*=.5
        if n%2==0:product[...,-1]*=.5
    elif basis=='cosine':
        f=np.arange(n)*500/n
        product=dct(x,norm='ortho')*dct(g,norm='ortho')
    else:raise ValueError(basis)
    loc=np.searchsorted(CUTS,f,side='right')-1
    return np.stack([product[...,loc==j].sum(-1) for j in range(len(CUTS))],axis=-1)

def scale_band(x,lo,hi,gain):
    n=x.shape[-1]
    f=np.fft.rfftfreq(n,.001)
    z=np.fft.rfft(x)
    z[...,(f>=lo)&(f<hi)]*=np.asarray(gain)[...,None]
    return np.fft.irfft(z,n=n,axis=-1)

def decompose(x):
    x=np.asarray(x,float)
    value,grad=amplitude(x)
    parts=[terms(x,grad,name) for name in ['fourier','cosine']]
    for q in parts:
        np.testing.assert_allclose(q.sum(-1),value,rtol=2e-7,atol=1e-10)
    low=amplitude(scale_band(x,64,np.inf,0),False)
    return value,parts[0],parts[1],low
