"""Synthetic validation for S583, with no held observations."""
import numpy as np
from scipy.linalg import helmert
from rest_mdm import MOTOR,normalize,measured,invroot
from compact_transport import Compact,fit_shift


def cov(a):
    x=helmert(a.shape[1])@a
    return normalize(x@x.swapaxes(1,2))


def test():
    rng=np.random.default_rng(583)
    p=cov(rng.normal(size=(20,7,200)))
    inv=invroot(cov(rng.normal(size=(10,7,200)))).reshape(5,2,6,6)
    offset=rng.normal(size=5)
    for i,ch in enumerate(MOTOR):
        op=Compact(p,inv,np.ones(5),offset,ch)
        task=rng.normal(size=(16,7,200))
        survive=np.delete(task,i,axis=1)
        m=cov(survive)
        old=op.predict(m)
        t=task+rng.normal(size=(16,1,200))*50
        t[:,i]=rng.normal(size=(16,200))*25
        alternative=measured(cov(t),op.P)
        np.testing.assert_allclose(m,alternative,atol=1.e-10)
        np.testing.assert_allclose(old,op.predict(alternative),atol=1.e-9)
        np.testing.assert_allclose(op.P@op.lift.lift(m)@op.P.T,m,atol=1.e-10)
    a,b=rng.normal(size=(2,5,20))
    c=fit_shift(a,b)
    s=rng.normal(size=5)
    old=((a-b-c[:,None])**2).sum(1)
    new=((a-b-(c+s)[:,None])**2).sum(1)
    np.testing.assert_allclose(new-old,20*s*s,atol=1.e-12)
    print('all seven masks, arbitrary absent signals and common mode, optimal fitting check passed')


if __name__=='__main__':test()
