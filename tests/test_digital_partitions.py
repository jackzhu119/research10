import unittest
import numpy as np
from digital_partitions import refine,score,partition,crossover

class DigitalTest(unittest.TestCase):
    def test_equivalence_classes(self):
        rng=np.random.default_rng(75)
        for j in range(1,19):
            n=1<<j
            x=rng.integers(max(1,n//32),size=n,dtype=np.int32)
            y=rng.integers(4096,size=n,dtype=np.int32)
            if j%2:y%=4
            z=refine(x,y)
            v=x.astype(np.int64)*4096+y
            _,q,c=np.unique(v,return_counts=True,return_inverse=True)
            np.testing.assert_array_equal(z,q)
            a=score(z)
            self.assertAlmostEqual(j-np.log2(c[q]).mean(),a['bits'],places=9)
            count=np.bincount(z[n//2:],minlength=len(c))
            self.assertEqual(a['hard'],.5+.5*c[(count==c)|(count==0)].sum()/n)
            self.assertEqual(a['mode'],np.maximum(c-count,count).sum()/n)
            total=1.
            for b in range(j):
                m=(np.arange(n)>>b)&1
                k=np.bincount(z,weights=m)
                total+=c[(k==c)|(k==0)].sum()/n
            self.assertEqual(a['forced'],total)
    def test_pair_matching(self):
        rng=np.random.default_rng(137)
        x=rng.normal(size=(20,100));clocks={}
        for arm,order,n,probe in crossover(2,'MI',10):
            clocks[arm,order]=n
            v=list(partition([a[:k] for a,k in zip(x,n)],750,54.6,probe,arm!='crossed'))
            self.assertEqual(len(v),27)
            if arm!='crossed':self.assertEqual(max(t['closed_change'] for t in v),0)
        for arm in ['matched','crossed']:
            np.testing.assert_array_equal(clocks[arm,1]+clocks[arm,-1],198)
            self.assertEqual(sorted(clocks[arm,1]),[98]*10+[100]*10)
    def test_guard(self):
        with self.assertRaises(ValueError):refine(np.array([0,1],np.int32),np.array([-1,0],np.int32))
        with self.assertRaises(ValueError):score(np.arange(7,dtype=np.int32))
