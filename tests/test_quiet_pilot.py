import unittest
import numpy as np
from quiet_pilot import design,fit,predict,MODELS
from quiet_risk import ErrorCurve,sigmoid


class TestPilot(unittest.TestCase):
    def test_asymmetric_cues(self):
        d=design(np.r_[np.ones(9,int),0],[1]*10,[0]*6+[1]*4)
        np.testing.assert_allclose(d,[[1,0,.8,1,.2,.6,-.4],[0,1,-.8,-1,-.2,-.4,.6]])
        d=design([0]*10,[1]*10,[1]*10)
        np.testing.assert_allclose(d[:,4:],[[ -1,0,-1],[1,-1,0]])
        with self.assertRaises(ValueError):design([1]*10,[1]*20,[1]*20)
        with self.assertRaises(ValueError):design([1]*10,[1]*10,[2]*10)

    def test_prediction(self):
        rng=np.random.default_rng(320)
        q,p,c=rng.integers(0,2,(3,42,10))
        x=np.stack(list(map(design,q,p,c)))
        y=rng.uniform(.04,.97,(len(x),2))
        z=ErrorCurve.fit(q,y)
        np.testing.assert_allclose(fit(x,y,'quiet'),[z.left,z.right,z.slope],atol=1e-10)
        for name in MODELS:
            b=fit(x,y,name)
            a=predict(x,name,b)
            np.testing.assert_allclose(a.mean(0),y.mean(0),atol=1.e-10)
        y0=np.tile([.25,.61],(len(x),1))
        c=np.tile([0,1]*5,(len(x),1))
        x=np.stack(list(map(design,q,p,c)))
        b=fit(x,y0,'joint')
        self.assertLess(abs(b[2]),1e-10)
        np.testing.assert_allclose(predict(x,'joint',b),y0,atol=1e-10)
        with self.assertRaises(ValueError):fit(x,y0,'guess')
        with self.assertRaises(ValueError):fit(x,y0+.8,'joint')
        with self.assertRaises(ValueError):predict(x,'joint',b[:-1])

if __name__=='__main__':unittest.main()
