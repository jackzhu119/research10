import unittest
from choice_rng import design,grid,baselines,grade
from thapa_history import recency
import numpy as np
class TestRNG(unittest.TestCase):
    def test_stan(self):
        self.assertAlmostEqual(grid()[0,-1],np.sqrt(8))
        y=np.random.default_rng(235).integers(9,size=200)
        x,r=design(y)
        gap=np.ones(9)
        for j,t in enumerate(y[:-1]):
            gap+=1;gap[t]=1
            np.testing.assert_allclose(x[j,:,2],np.log2(gap))
            np.testing.assert_equal(r[j],recency(y[:j+1],9))
            self.assertEqual(np.argmax(x[j,:,0]),t)
        y[100:]=0
        a,b=design(y)
        np.testing.assert_equal(a[:100],x[:100])
        np.testing.assert_equal(b[:100],r[:100])
    def test_uniform(self):
        y=np.random.default_rng(239).integers(9,size=(5,200))
        v=list(map(design,y))
        x,r=[np.stack([q[i]for q in v])for i in range(2)]
        z,a=baselines(y,r,x)
        for q in z.values():
            self.assertEqual(q.shape,(5,100,9))
            np.testing.assert_allclose(np.exp(q).sum(-1),1.)
        u=grade(z['uniform'],y[:,100:])
        np.testing.assert_allclose(u['accuracy'],1/9)
        np.testing.assert_allclose(u['nats'],0,atol=1e-13)
if __name__=='__main__':unittest.main()
