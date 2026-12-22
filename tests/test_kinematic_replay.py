import unittest
from kinematic_replay import *
class Scores(unittest.TestCase):
    def test_categories(self):
        g=np.random.default_rng(274)
        u=g.random((2,2,4,4));u/=u.sum(-1,keepdims=True)
        v=g.integers(0,4,(2,2,240))
        q,d=weights(u,v);p=products(q,d)
        self.assertEqual(p.shape,(10,3,16,16))
        for j in range(240):
            i=j//48
            self.assertAlmostEqual(p[i+5,j//16%3,j%16,14],u[1,0,3,v[1,0,j]]*u[1,1,2,v[1,1,j]])
    def test_metrics(self):
        y=np.arange(16)[None,:]
        p=np.eye(16)[y]
        for k,(ok,b,l)in scores(p,y):
            np.testing.assert_array_equal(ok,1.)
            np.testing.assert_array_equal(b,4. if k=='joint'else 2.)
            np.testing.assert_array_equal(l,0.)
        for k,(ok,b,l)in scores(p*0.+.0625,y):
            np.testing.assert_array_equal(ok,.0625 if k=='joint'else .25)
            np.testing.assert_array_equal(b,0.)
