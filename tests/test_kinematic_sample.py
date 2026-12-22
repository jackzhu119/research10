from kinematic_sample import *
import unittest,itertools
class Strokes(unittest.TestCase):
    def test_stroke(self):
        v=np.array([0,0,4,120,120,148,175,175,170,2,0,0,-120,-350,-350])
        a,b,c=strokes(np.stack([v,np.zeros_like(v)],axis=1))
        np.testing.assert_equal(a,[2,8,12]);np.testing.assert_equal(b,[6,10,13])
        self.assertEqual(c['changes'],4)
        np.testing.assert_array_equal(axis(np.array([[0,0],[7,3],[8,-12],[5,5],[-2,1]])),[0,2,3,0,4])
    def test_brute(self):
        rng=np.random.default_rng(270)
        for n in range(1,6):
            for m in range(n,10):
                for _ in range(12):
                    x,y=map(np.sort,(rng.integers(30,size=n),rng.integers(30,size=m)))
                    scores=[np.abs(x-y[list(z)]).sum()for z in itertools.combinations(range(m),n)]
                    a,b,c,tie=pair(x,y)
                    self.assertEqual(c,min(scores));self.assertEqual(c,np.abs(x[a]-y[b]).sum())
                    self.assertEqual(tie,scores.count(min(scores))>1)
    def test_bin(self):
        x=np.arange(6000.).reshape(1000,6)
        q=clips(x,np.array([100,400,80]),np.array([0,0,50]),np.full(3,1000),-100,0,width=25)
        np.testing.assert_equal(q[0],x[:100].reshape(4,25,6).mean(1))
        self.assertTrue(np.isnan(q[-1]).all())
