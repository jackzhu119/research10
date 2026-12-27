import unittest
import numpy as np
from filtered_nominal import salience
from layout_prior import inclusion,uniform
from display_attribution import batch,reassignment,selected


class DesignDiagnostics(unittest.TestCase):
    def test_cutoff(self):
        a=np.r_[np.arange(9),np.zeros(4)]
        y=selected(a)[0]
        self.assertAlmostEqual(y.sum(),9,places=13)
        np.testing.assert_allclose(y[a==0],.2)

    def test_dp(self):
        rng=np.random.default_rng(541)
        x=rng.standard_normal((17,80))
        a=batch(x,4,5)
        np.testing.assert_allclose(a,np.stack([inclusion(i,4,5)for i in x]),atol=1.e-13)
        p=np.array(uniform(80,4,5))
        y=np.zeros(80,bool);y[[5,21,35,75]]=True
        half=reassignment(x[0],y,p,rng,30)
        np.testing.assert_array_equal(half[:,y],np.broadcast_to(x[0,y],(30,4)))
        by_static=(selected(half+np.log(p/(1-p)))*y).sum(1)
        self.assertEqual(np.ptp(by_static),0)

    def test_pearson(self):
        rng=np.random.default_rng(542)
        t=np.arange(10)*13
        x=rng.standard_normal(340)
        a=x[t[:,None]+np.arange(154)]
        u=a+rng.standard_normal((10,1))
        np.testing.assert_allclose(salience(u),-1,rtol=0,atol=1.e-14)
        p=rng.permutation(len(u))
        u=rng.normal(size=u.shape)
        u[5]=0
        v=salience(u)
        np.testing.assert_allclose(salience(u[p]),v[p],atol=1.e-13)
        for j in [0,1]:
            z=max(np.corrcoef(r[13:],s[:-13])[0,1]for k,b in enumerate(u)if k not in (j,5)
                    for r,s in [(u[j],b),(b,u[j])])
            self.assertAlmostEqual(-v[j],max(0.,z))
