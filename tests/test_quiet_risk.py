import unittest
import numpy as np
from quiet_risk import disagreement,ErrorCurve,brier,rates
from scipy.special import expit


class TestRisk(unittest.TestCase):
    def test_projection(self):
        q=(np.arange(10)[None,:]<np.arange(11)[:,None])
        x=np.linspace(-1,1,11)
        p=expit(np.array([-.8,.3])+1.27*np.stack([x,-x],1))
        c=ErrorCurve.fit(q,p)
        np.testing.assert_allclose([c.left,c.right,c.slope],[-.8,.3,1.27],atol=1e-12)
        np.testing.assert_allclose([c.predict(t)for t in q],p,atol=1e-12)
        r=ErrorCurve.fit(1-q,p[:,::-1])
        np.testing.assert_allclose([r.left,r.right,r.slope],[.3,-.8,1.27],atol=1e-12)

    def test_common(self):
        q=np.random.default_rng(682).integers(0,2,(31,20))
        x=np.array([2*disagreement(t)-1 for t in q])
        p=expit(-.3-.71*x)
        a=ErrorCurve.fit(q,p,False)
        np.testing.assert_allclose([a.left,a.right,a.slope],[-.3,-.3,-.71],atol=1e-12)

    def test_rates(self):
        y=np.array([0,0,0,1,1]);z=np.array([1,0,0,0,1])
        np.testing.assert_allclose(rates(y,z),[1/3,.5])
        p=np.array([.1,.7])
        np.testing.assert_allclose(brier(p,rates(y,z)),
              [((p[j]-(y!=z)[y==j])**2).mean()for j in range(2)])
        np.testing.assert_allclose(disagreement([0]*7+[1]*3),[.3,.7])

    def test_reject(self):
        for x in [[1,2]*5,[1]*11,[0.]*10]:
            with self.assertRaises(ValueError):disagreement(x)
        with self.assertRaises(ValueError):rates([1,1],[0,1])
        with self.assertRaises(ValueError):brier(1.2,1)
        with self.assertRaises(ValueError):ErrorCurve.fit([[1]*10]*3,[[.2,.4]]*3)
        with self.assertRaises(ValueError):ErrorCurve.fit([[1]*10,[0]*10],[[1,0],[0,1]])
        with self.assertRaises(ValueError):ErrorCurve(1,0,np.nan)


if __name__=='__main__':unittest.main()
