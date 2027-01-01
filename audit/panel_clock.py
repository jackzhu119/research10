"""Common calibrated flash readout under S754 physical clock checks."""
import numpy as np,pandas as pd
from device_panels import (BASE,ROOT,tab,name,rows,EYE,TIMES,TRUTH,OUT,NEW,VIEW,
                           digest,save,verify)
from flash_lda import head,moments,margin


def inputs(a):
    if a['panel']in NEW:
        with np.load(name(a))as z:return dict(z)
    t={}
    for k in ('s','x'):
        with np.load(VIEW/a['source']/('%03d-%s.npz'%(a['prior'],k)))as z:t.update(dict(z))
    return t


def truth(a):
    f=name(a,TRUTH)if a['panel']in NEW else VIEW/a['source']/('%03d-y.npz'%a['prior'])
    with np.load(f)as f:
        assert np.all(f['status']=='usable')
        return f['cue'].astype(int),f['flags'].astype(int)


def frame(a):
    return pd.read_csv(name(a,TIMES).with_suffix('.csv'))


def features(x):
    """Post-only rectangle contrasts. Remove the per-site pre-event constants."""
    x=np.asarray(x[:,4:],float)
    assert x.shape[1:]==(12,8)and np.isfinite(x).all()
    d=x-x.mean(2,keepdims=True)
    d-=d.mean(1,keepdims=True)
    # Form differences first, cancel both pre-baseline and common mode;
    # reconstruct the doubly centered contrasts without access to either.
    v=(x-x[:,:1])-(x[:,:,:1]-x[:,:1,:1])
    v=v-v.mean(1,keepdims=True)-v.mean(2,keepdims=True)+v.mean((1,2),keepdims=True)
    np.testing.assert_allclose(v,d,rtol=0,atol=2.e-10)
    return d.reshape(len(x),-1),abs(d-v).max()


def signal(a,labels=False):
    u=inputs(a)
    h=frame(a).loc[:,['trial','start','first','end','last','stop','exposures']]
    assert u['rate']==256 and u['supported'].all()
    assert u['channels'].tolist()==['Fz','Cz','P3','Pz','P4','PO7','PO8','Oz']
    x,err=features(u['x'])
    d=u['mask'].astype(int);j=u['trial'];t=u['tick']
    np.testing.assert_array_equal(np.bincount(j),h.exposures)
    assert (t>=h.start.to_numpy()[j]).all()
    keep=t+154<=h.stop.to_numpy()[j]
    assert (np.diff(keep.astype(int))[np.diff(j)==0]<=0).all()
    r=dict(x=x,m=d,j=j,t=t,times=h,keep=keep,shape=u['shape'],error=err)
    if labels:
        assert a['phase']=='Train'
        y,b=truth(a)
        np.testing.assert_array_equal(d[np.arange(len(d)),y[j]],b)
        r.update(target=y,role=b)
    return r


def train(items):
    x,y=[np.concatenate([r[key][r['keep']]for r in items])for key in ('x','role')]
    return head(moments(x,y))
