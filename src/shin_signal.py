"""Acquire BCI2000 amplitude features at native 128 ms; uses no duration or adaptation parameters."""
import numpy as np

def montage():
    m=np.zeros((16,2))
    m[6,0]=m[8,1]=1.
    m[[2,5,7,10],0]=-.25
    m[[4,7,9,12],1]=-.25
    return m

def align(x,scheme='sequential'):
    if scheme=='unchanged':return np.asarray(x,float)
    if scheme!='sequential':raise ValueError('Unknown alignment')
    ratio=np.arange(x.shape[1])/x.shape[1]
    return x*(1-ratio)+np.vstack([np.zeros((1,x.shape[1])),x[:-1]])*ratio

def spectral(z):
    """Burg order 16, mean removal, midpoints in the 8..13 Hz band on 250 Hz data."""
    f=b=z-z.mean(-1,keepdims=True)
    energy=(f*f).mean(-1)
    co=np.zeros((*z.shape[:-1],17));co[...,0]=1.
    for k in range(1,17):
        u=f[...,1:];v=b[...,:-1]
        den=np.sum(u*u,axis=-1)+np.sum(v*v,axis=-1)
        mul=np.divide(-2*np.sum(u*v,axis=-1),den,out=np.zeros_like(den),where=den>0)
        f,b=u+mul[...,None]*v,v+mul[...,None]*u
        co[...,1:k+1]+=mul[...,None]*co[...,k-1::-1]
        energy*=1-mul*mul
    freq=8.+(np.arange(20)+.5)*5/20
    basis=np.exp(-2j*np.pi*np.arange(17)[:,None]*freq/250.)
    power=energy*(abs(co@basis)**-2).mean(-1)*10/250
    if not np.all(np.isfinite(power)&(power>=0)):raise ValueError('Invalid spectrum')
    return power

def spectrum(x,blocks,scheme='sequential',window=125):
    z=align(x,scheme)@montage()
    end=(blocks+1)*32
    assert (end>=window).all() and end.max()<=len(x)
    return spectral(z.T[:,end[:,None]+np.arange(-window,0)]).T

def packets(signal,begin,end,scheme='sequential',window=125):
    idx=np.concatenate([np.arange(s,e) for s,e in zip(begin,end,strict=True)])
    power=spectrum(signal,idx,scheme,window)
    return np.split(power[:,1]-power[:,0],np.cumsum(end-begin)[:-1])

def supported(x,p):
    # Omit the last point, possibly saturated on the reported screen, and unknown initial rounding.
    assert len(x)-len(p) in (0,1)
    p=p[:len(x)-1]
    q=x[1:-1];y=np.diff(p)
    assert len(q)==len(y)
    usable=(p[:-1]>0)&(p[:-1]<4095)&(p[1:]>0)&(p[1:]<4095)
    return q[usable],y[usable]

def line(q,y):
    if len(q)<2:return np.full(4,np.nan)
    a=q-q.mean();b=y-y.mean()
    if min(a@a,b@b)<=0:return np.full(4,np.nan)
    g=(a@b)/(a@a)
    rho=(a@b)/np.sqrt((a@a)*(b@b))
    return np.array([g,q.mean()-y.mean()/g,np.sqrt(np.mean((b-g*a)**2)),rho])
