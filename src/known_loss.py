"""Matched known-set loss controls in seven-site motor contrasts."""
from functools import lru_cache
import numpy as np
from scipy.linalg import helmert
from rest_mdm import MOTOR,Conditional,measured,normalize,subset
from power_state import validate


@lru_cache(None)
def matrices(missing):
    if (not isinstance(missing,tuple) or not 1<=len(missing)<=5 or
            any(type(k)!=int or not 0<=k<7 for k in missing) or
            missing!=tuple(sorted(set(missing)))):
        raise ValueError('Supply the fixed unavailable physical indices in increasing order')
    from mne.channels import make_standard_montage
    from mne.channels.interpolation import _make_interpolation_matrix
    p={k.upper():v for k,v in make_standard_montage('standard_1020').get_positions()['ch_pos'].items()}
    xyz=np.asarray([p[h]for h in MOTOR])
    keep=np.array([i for i in range(7)if i not in missing])
    T=subset(MOTOR,[MOTOR[i]for i in keep])
    full=np.zeros((7,len(keep)))
    full[keep]=np.eye(len(keep))
    weights=_make_interpolation_matrix(xyz[keep],xyz[list(missing)],alpha=1.e-5)
    np.testing.assert_allclose(weights.sum(1),1.,rtol=0,atol=1.e-7)
    full[list(missing)]=weights/weights.sum(1,keepdims=True)
    J=helmert(7)@full@helmert(len(keep)).T
    np.testing.assert_allclose(T@J,np.eye(len(keep)-1),atol=1.e-12)
    return keep,T,J


def complete(quiet,observed,missing):
    keep,T,J=matrices(missing)
    q=normalize(validate(quiet,6,20))
    v=normalize(validate(observed,len(keep)-1))
    state=Conditional.from_reference(T,q.mean(0))
    out={'spline':J@v@J.T,
         'mean':state.lift(v,False),'conditional':state.lift(v,True),'average':T.T@v@T}
    for k,x in out.items():
        np.testing.assert_allclose(T@x@T.T,v,rtol=0,atol=1.e-9)
        out[k]=normalize(x)
    return out


def physical_views(raw,missing):
    """raw: centered unreferenced 7 by 7 physical scatter as stored.
    'flat' sets the centered contrast of a constant-amplitude channel to
    zero on the original reference before applying common contrasts.
    """
    m=validate(raw,7)
    keep,_,_=matrices(missing)
    lost=np.zeros_like(m)
    lost[:,keep[:,None],keep]=m[:,keep[:,None],keep]
    v=measured(m[:,keep[:,None],keep],helmert(len(keep)))
    return v,measured(lost,helmert(7))
