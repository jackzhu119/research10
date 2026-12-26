import sys,unittest
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/k)for k in ['src','audit']]
from support_likelihood import *
from choice_support import centered

class TestChoiceEM(unittest.TestCase):
    def test_estimator(self):
        rng=np.random.default_rng(932)
        t,k,d,r=24,6,4,8
        h=np.array([1.,-.7,-.9,.4])
        U=np.stack([centered(np.eye(k)[rng.integers(0,k,size=t)])for _ in range(6)])
        x=r*U[...,None]*h+.05*rng.normal(size=(6,t,k,d))
        C=np.eye(d)
        a,p,c=fit(x,C,h,r,True)
        self.assertGreater(len(p),1)
        self.assertTrue((np.diff(p)>=-1.e-10).all())
        self.assertTrue(c)
        np.testing.assert_allclose(a,h,atol=.003)
        b,e=train_models(x,C,-h,r)
        np.testing.assert_allclose(a,b['em_profile'])
if __name__=='__main__':unittest.main()
