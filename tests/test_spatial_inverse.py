import unittest
import numpy as np
from spatial_inverse import build,quarter,detrend
from burg_attribution import amplitude
class Tests(unittest.TestCase):
    def test_derivative(self):
        rng=np.random.default_rng(95)
        z=[]
        for j,n in enumerate([4,11,18,20,17]):
            a=rng.normal(size=(6,n,160))+np.arange(160)*.022
            y=rng.normal(size=n);y[1]=np.nan
            z.append((a,y,'UD' if j%2 else 'LR'))
        for row in [0,1]:
            c=build(z,np.array([0,1,0,0,0,-.25]),row,2)
            u=rng.normal(size=5)
            _,g=c.objective(u)
            for i in range(5):
                d=np.eye(5)[i]*1.e-5
                num=(c.objective(u+d)[0]-c.objective(u-d)[0])/2.e-5
                self.assertAlmostEqual(float(g[i]),num,places=6)
    def test_held_lattice(self):
        rng=np.random.default_rng(931)
        w=np.array([0.,-.25,1.,0.,0.,-.25])
        a=np.array([1.,0.,-.25,0.,-.25,0.])
        z=[]
        for j in range(8):
            x=rng.normal(size=(6,26,160))
            y=detrend(x,j%2==0)
            lr=amplitude(np.einsum('bc,cnt->bnt',np.stack([a,w]),y),False)
            v=(1.+rng.random())*(-lr[0]+(-1 if j%2 else 1)*lr[1])+rng.normal()
            z.append((x,v,'UD' if j%2 else 'LR'))
        c=build(z,a,1,2)
        out,res=c.fit(np.array([0.,0.,1.,0.,-.25,-.25]))
        np.testing.assert_array_equal(quarter(out),w)
        self.assertLess(res['objective'],1.e-9)
