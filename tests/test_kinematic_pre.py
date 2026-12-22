import unittest
from kinematic_pre import *
class Pre(unittest.TestCase):
    def test_no_held(self):
        rng=np.random.default_rng(271)
        x=rng.normal(size=(24,8))
        y=rng.normal(size=(24,8))
        b=np.arange(24)//8;d=np.arange(24)%4+1
        z=score(x,y,b,d)
        y[:8]*=-17
        q=score(x,y,b,d)
        for i in [0,1,4]:np.testing.assert_array_equal(z[i][:8],q[i][:8])
        h=score(np.zeros_like(x),y,b,d)
        np.testing.assert_allclose(h[1],.5)
    def test_negative(self):
        q=np.arange(71,dtype=float)[None,:]
        np.testing.assert_allclose(sensor(q,'scalp'),np.arange(-27,28)[None,:])
        np.testing.assert_array_equal(sensor(q,'hand'),[[64,65]])
        np.testing.assert_array_equal(sensor(q,'display'),[[69,70]])
