import numpy as np,unittest
from cmt_context import project
from cmt_seam import metrics,axes,components
class Error(unittest.TestCase):
    def test_pure(self):
        t=np.arange(2500)*.001
        y=np.array([np.sin(2*np.pi*f*t)for f in [3.6,20.4,112.8]])
        p,h,s,_=project(y)
        for upper in [32,100]:
            v,mask=metrics(p,h,s,upper)
            self.assertGreater(v['gain'][0],.6)
            self.assertLess(v['gain'][1],0)
            self.assertAlmostEqual(v['gain'][1],-.5*v['loss'][1],places=7)
    def test_correlated(self):
        y=np.random.default_rng(258).normal(size=(5,3,2500))
        p,h,s,_=project(y)
        for u in [32,100]:
            v,mask=metrics(p,h,s,u)
            np.testing.assert_allclose(v['gain'],v['low_edge']+v['high_edge']+v['interference']-v['lost'],atol=1e-12)
    def test_zero(self):
        p,h,s,_=project(np.zeros((2,2500)))
        v,g=metrics(p,h,s,100)
        self.assertFalse(g.any());self.assertTrue(np.isnan(v['gain']).all())
