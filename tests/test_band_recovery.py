import numpy as np,unittest
from band_recovery import solve,square,atoms
class Recovery(unittest.TestCase):
    def test_four(self):
        g=solve(4,8,4,1,2)
        np.testing.assert_allclose(g.V,[[.75,-.25],[-.25,.75]])
    def test_dense_and_radius(self):
        rng=np.random.default_rng(262)
        for n,N,fs in [(10,20,10),(15,35,15),(14,39,14),(64,320,128)]:
            g=solve(n,N,fs,1,4)
            D=np.eye(N)-np.roll(np.eye(N),1,axis=0)
            W=np.linalg.pinv(D.T@D,hermitian=True)
            F=atoms(N,fs,1,4)[0];A=g.A;B=A@F.T@F
            np.testing.assert_allclose(g.B,B,atol=1.e-13)
            np.testing.assert_allclose(g.V,A@W@A.T,atol=1.e-10)
            np.testing.assert_allclose(g.G,B@W@A.T,atol=1.e-10)
            z=rng.normal(size=len(A))
            x=W@A.T@np.linalg.solve(g.V,z)
            np.testing.assert_allclose(B@x,g.M@z,atol=1.e-10)
            # Adversarial points in both directions attain conditional radius.
            T=W-W@A.T@np.linalg.solve(g.V,A@W)
            e,u=np.linalg.eigh(g.S)
            v=T@B.T@u[:,-1]/np.sqrt(e[-1])
            for h in [x-v,x+v]:
                np.testing.assert_allclose(A@h,z,atol=1.e-9)
                self.assertAlmostEqual(square(B@h-g.M@z),e[-1],places=8)
                self.assertAlmostEqual(g.band_budget(z/np.sqrt(n),square(D@h)),1.,places=8)
    def test_bridge(self):
        g=solve(40,200,80,8,28)
        rng=np.random.default_rng(257)
        x=rng.normal(size=(20,200));crop=x[:,80:120]
        a=np.linspace(0.,1.,162)[1:-1]
        gap=crop[:,[-1]]*(1.-a)+crop[:,[0]]*a
        y=np.column_stack([gap[:,80:],crop,gap[:,:80]])
        np.testing.assert_allclose(crop@g.bridge.T,y@g.B.T,atol=1e-12)
        r=square(np.diff(np.c_[x,x[:,0]]))
        np.testing.assert_allclose(g.full_budget(crop,r),r-square(np.diff(np.c_[y,y[:,0]])))
        np.testing.assert_allclose(np.sum(g.bridge,1),0.,atol=1.e-12)
        np.testing.assert_allclose(x@g.A.T,crop@g.F.T)
    def test_shift(self):
        g=solve(500,2500,1000)
        np.testing.assert_allclose(g.Q@g.Q,g.Q,atol=1e-12)
        np.testing.assert_allclose(g.Q@g.F@np.arange(500),0.,atol=1.e-9)
