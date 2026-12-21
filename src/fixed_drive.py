"""Causal fixed-clock external inputs. Always use microvolts, [channels,time]."""
import numpy as np
from native_signal import NEIGHBORS

def spatial(x,names,kind='laplace'):
    y=np.asarray(x,float)
    labels=[t.upper().strip('.') for t in names]
    if y.ndim!=2 or len(y)!=len(labels) or len(set(labels))!=len(labels):
        raise ValueError('Expected unique named channels by native samples')
    cols={k:y[i] for i,k in enumerate(labels)}
    out=[]
    for k in ['C3','C4']:
        a=cols[k]
        if kind=='laplace':a=a-np.mean([cols[z] for z in NEIGHBORS[k]],0)
        elif kind=='three':
            a=a-np.mean([cols[z] for z in NEIGHBORS[k] if z not in ('C5','C6')],0)
        elif kind!='native':raise ValueError('Unknown layout')
        out.append(a)
    return np.stack(out)

def alpha(samples,ends,fs):
    """Band amplitude from the trailing half second, last index ends-1."""
    x=np.asarray(samples,float);e=np.asarray(ends)
    if int(fs)!=fs or fs%2:raise ValueError('Need an even native sample rate')
    n=int(fs)//2
    if x.ndim!=2 or x.shape[0]!=2 or not np.issubdtype(e.dtype,np.integer):
        raise ValueError('Bad clock or signal axes')
    if not (n>=16 and (e>=n).all() and (e<=x.shape[1]).all()):raise ValueError('Window outside recording')
    h=np.hanning(n+1)[:-1]
    a=np.lib.stride_tricks.sliding_window_view(x,n,axis=1)[:,e-n,:]
    q=np.fft.rfft((a-a.mean(-1,keepdims=True))*h,axis=-1)
    power=(np.abs(q[...,4:7])**2).sum(-1)*2/(n*(h@h))
    amp=np.sqrt(power)
    return np.moveaxis(amp,0,-1)

def rightward(amp):
    if amp.shape[-1]!=2:raise ValueError('Expected C3 then C4')
    return amp[...,1]-amp[...,0]

def features(x,names,c):
    fs=c.fs
    start=c.start;next_event=np.r_[start[1:],x.shape[-1]]
    active=c.code>0;short=active&(c.n<4*fs)
    no_support=active&~short&((start+4*fs>next_event)|(start<fs//2))
    select=np.flatnonzero(active&~short&~no_support)
    z=spatial(x,names)
    clock=np.arange(1,101)*fs//25
    amps=alpha(z,start[select,None]+clock,fs)
    pre=np.full((len(select),25,2),np.nan)
    prior=start[select]-fs>=fs//2
    pre[prior]=alpha(z,start[select[prior],None]+clock[:25]-fs,fs)
    ok=np.isfinite(amps).all((1,2))
    out=dict(active=active.sum(),short=short.sum(),unsupported=no_support.sum(),
       nonfinite=(~ok).sum(),valid=ok.sum(),left=(c.code[select[ok]]==1).sum(),
       right=(c.code[select[ok]]==2).sum(),missing_pre=(~prior[ok]).sum())
    return select[ok],amps[ok],pre[ok],out
