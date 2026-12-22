import unittest
import numpy as np
from single_read import verify,packets,LENGTHS,two_predictions,literal,alternatives

class SingleReadTest(unittest.TestCase):
    def test_prescribed(self):
        rng=np.random.default_rng(171)
        x=rng.normal(size=(36,100))
        q=verify(x,rng)
        self.assertEqual([r['older'] for r in q],list(range(2,9)))
        for r in q:self.assertTrue(r['one']<=r['prefix']<=r['all_ticks'])
    def test_exact_lag(self):
        x=np.random.default_rng(172).normal(size=(36,100))
        p=packets(x,LENGTHS)
        ref=literal(p,np.zeros(18,int))
        for j in range(18):
            y=np.zeros(18,int);y[j]=1
            z=literal(p,y)
            hit=np.where(np.max(abs(z-ref),axis=1)>1e-10)[0].tolist()
            self.assertEqual(hit,[j+7] if 1<=j<=7 else list(range(8,15)) if j==8 else [])
        with self.assertRaises(ValueError):two_predictions(p,9)
    def test_equal(self):
        x=np.arange(30)/20
        r=alternatives(x,8,[.1,1.],[.1,1.])
        self.assertEqual(r['all_ticks']+r['prefix']+r['one'],0)
