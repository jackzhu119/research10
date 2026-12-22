import unittest
import numpy as np
from stopped_pairs import tree,audit,views,product_check
from digital_partitions import partition

class StoppedTest(unittest.TestCase):
    def test_all_paths(self):
        rng=np.random.default_rng(172)
        for L in [18,80,750]:
            x=rng.standard_normal((14,70))+rng.normal(size=(14,1))
            for stop in [True,False]:
                t=tree(x,L,stop)
                for c in range(64):audit(t,x,c,L,stop)
                n,d,k=product_check(t)
                self.assertEqual(k,64*d)
                q=list(views(t,stop))
                for r in q:self.assertTrue(0<=r['hard']<=r['mode']<=1)
                if not stop:
                    v=list(partition(list(x),L,54.6,np.zeros(7,int),True))
                    row=[r for r in q if r['view']=='open']
                    for a,b in zip(row,[w for w in v if w['view']=='open'],strict=True):
                        for key in ['bits','hard','mode','unique','forced']:self.assertAlmostEqual(a[key],b[key])
    def test_pending_singleton(self):
        x=np.ones((6,20));x[0,0]=100
        t=tree(x,750)
        self.assertTrue(t[0][7,0])
        for c in range(4):audit(t,x,c)
    def test_no_retrocausality(self):
        x=np.random.default_rng(173).normal(size=(12,60))
        a=list(views(tree(x)));x[7,1:]=2000
        b=list(views(tree(x)))
        for v,w in zip(a,b):
            if v['probe']<4 or (v['probe']==4 and v['view']!='retro'):
                for k in ['bits','forced','hard','mode','target']:self.assertEqual(v[k],w[k])
