"""One clock-based control for a realized stopping time.
Inputs contain stimulus membership and times only. The recorded stop can
be downstream of EEG. It must not be described as a pre-trial covariate.
"""
import numpy as np

VIEWS=('available','same_run','last','first','uniform')


def clocks(masks,onset,end,frequency):
    """Observed stop is exclusive. The post-onset response window is 800ms."""
    d=np.asarray(masks);t=np.asarray(onset)
    if (d.ndim!=2 or d.dtype.kind not in 'biuf'or not len(d)or d.shape[1]<2 or
        not np.isin(d,[0,1]).all()or not d.any(1).all() or t.shape!=(len(d),)
        or t.dtype.kind not in 'iu' or type(end)is not int or type(frequency)is not int
        or frequency<=0 or int(t[0])<0 or end<=int(t[-1])or not (t[1:]>t[:-1]).all()):
        raise ValueError('Use increasing integer sample times, an exclusive stop and binary display masks')
    width=(4*frequency+4)//5
    k=int(np.searchsorted(t,end-width,side='right'))-1
    u=np.ones(d.shape[1],float)
    m=d.astype(float)
    votes=m/m.sum(1,keepdims=True)
    selected=m[k]if k>=0 else u
    z=np.array([selected,m.mean(0),m[-1],m[0],u])
    p=np.array([selected/selected.sum(),votes.mean(0),votes[-1],votes[0],u/len(u)])
    return k,z,p
