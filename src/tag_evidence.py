"""S191. Frequency-tagged visual stimuli. No labels in the reference fit."""
import numpy as np
from scipy.linalg import helmert
from wide_source import filtering
from functools import lru_cache

FREQ=(60/13,60/11,60/8,60/9)
WINDOWS={'before':-4.,'instruction':-2.,'action':.5}
REGIONS={'posterior':'P3 Pz P4 POz O1 Oz O2'.split(),
         'central':'FC1 FC2 C3 Cz C4 CP1 CP2'.split()}
HARMONICS={'joint':(1,2),'fundamental':(1,),'second':(2,)}
OMIT=(6,9,10)

def orth(x):
    """Orthonormal basis for centered channel row span, null columns set to zero."""
    x=x-x.mean(-1,keepdims=True)
    _,s,v=np.linalg.svd(x,full_matrices=False)
    keep=s>s[...,:1]*np.finfo(float).eps*max(x.shape[-2:])
    if np.any(~keep.any(axis=-1)):raise ValueError('Empty signal span')
    return v*keep[...,None]

@lru_cache(maxsize=12)
def reference(n,fs,harmonics):
    phase=2*np.pi*np.array(FREQ)[:,None,None]*np.array(harmonics)[None,:,None]*np.arange(n)/fs
    r=np.concatenate([np.cos(phase),np.sin(phase)],axis=1)
    return orth(r)

def cca(x,fs=500):
    """x: observations, channels, samples. Output largest canonical correlation."""
    if x.ndim!=3 or not np.isfinite(x).all() or x.shape[-1]<fs:raise ValueError('Insufficient data')
    p=orth(x);out={}
    for key,h in HARMONICS.items():
        r=reference(x.shape[-1],fs,h)
        q=p[:,None]@r.swapaxes(-1,-2)
        w=np.linalg.svd(q,compute_uv=False)[:,:,0]
        if np.max(w)>1+1.e-10:raise ArithmeticError('Correlation bound')
        out[key]=w
    for key in ['fundamental','second']:
        if (out[key]>out['joint']+1.e-10).any():raise ArithmeticError('Subspace bound')
    return out

def av_cov(x):
    """OAS in a fixed full-rank average-reference basis."""
    z=helmert(x.shape[1])@(x-x.mean(-1,keepdims=True))
    n=x.shape[2];k=x.shape[1]-1
    a=z@z.transpose(0,2,1)/n;tr=np.trace(a,axis1=1,axis2=2)
    if (tr<=0).any():raise ValueError('Flat')
    mu=tr/k;alpha=(a*a).mean((1,2))
    den=(n+1)*(alpha-mu**2/k)
    s=np.minimum(np.divide(alpha+mu**2,den,where=den>0,out=np.ones_like(den)),1.)
    v=(a*(1-s[:,None,None])+(s*mu)[:,None,None]*np.eye(k))/tr[:,None,None]
    if np.linalg.eigvalsh(v).min()<=0:raise ValueError('Non-SPD')
    return v

def measure(x,t,ch):
    if not np.issubdtype(t.dtype,np.integer) or len(set(ch))!=x.shape[1]:raise ValueError('Input layout')
    fs=500
    out={}
    for name,leads in REGIONS.items():
        raw=x[:,[ch.index(n) for n in leads]].T
        tag=filtering(raw,fs,(3.,30.))
        band=filtering(filtering(raw,fs,(1.,40.)),fs,(8.,30.))
        for label,sec in WINDOWS.items():
            pos=t[:,None]+int(sec*fs)+np.arange(2*fs)
            if pos.min()<0 or pos.max()>=len(x):raise ValueError('Missing samples')
            items=cca(tag[:,pos].transpose(1,0,2))
            items['cov']=av_cov(band[:,pos].transpose(1,0,2))
            for key,z in items.items():out[f'{name}_{label}_{key}']=z
    return out
