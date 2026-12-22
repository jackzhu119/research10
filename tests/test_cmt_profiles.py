import numpy as np,pandas as pd,unittest
from cmt_profiles import duration,select,around,GRID,measure,model,associations,repeated
class Profiles(unittest.TestCase):
    def test_known(self):
        a=1.-.5*np.exp(-((GRID+1300)/200)**2)+np.exp(-((GRID-510)/190)**2)
        z=np.stack([a,2*a])
        v=measure(z,np.ones_like(z))
        np.testing.assert_array_equal(v['trough_ms'],[-1300]*2)
        np.testing.assert_array_equal(v['peak_ms'],[510]*2)
        np.testing.assert_allclose(v['peri'],0,atol=1e-13)
        np.testing.assert_allclose(around(z,select(z,(0,800))),duration(z,410,610))
        self.assertAlmostEqual(duration(GRID,-200,700),250)
    def test_center(self):
        x=np.array([[1.,2,3],[1,2,6],[1,2,9]])
        a=associations(x,x)
        self.assertAlmostEqual(a[0],1)
        self.assertAlmostEqual(a[1],1)
        self.assertAlmostEqual(a[2]+a[3],1)
    def test_fixed(self):
        rng=np.random.default_rng(255)
        g=pd.DataFrame(dict(person=np.repeat(np.arange(20),42),block=1,trial=np.tile(np.arange(42),20)))
        z=rng.integers(0,3,len(g));s=rng.integers(0,2,len(g))
        y=5*(z==2)+2*(z==1)+s+np.cos(g.trial)+g.person
        a=g.assign(z=z,s=s,left=y,right=-y,local=2*y).iloc[3:]
        b,r,_=model(a,True);self.assertEqual(r,3)
        np.testing.assert_allclose(b[:,0],[2,5,1])
        z=a.trial%3;s=a.trial%2
        self.assertEqual(model(a.assign(z=z,s=s),True)[1],0)
