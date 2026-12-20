import unittest
import numpy as np
from reach_witness import available
from contact import Contact

class Tests(unittest.TestCase):
    def test_corner_and_exchange(self):
        for sign in (1,-1):
            mu=np.array([-2.27218835*sign,-5.99680573])
            sd=np.array([2.36918782,7.63901275])
            l,h,path,method=available(mu,sd)[2]
            self.assertEqual((l,h,method),(42,42,'corner'))
            self.check(mu,sd,path,3)
    def check(self,mu,sd,path,code):
        m=Contact(len(mu),feedback=1.5)
        self.assertTrue(len(path))
        for j,(left,right) in enumerate(path,1):
            self.assertGreaterEqual(min(left,right),0.)
            x=np.array([right-left,-right-left])[-len(mu):]
            result=m.push((x-mu)/sd)
            if j<len(path):self.assertIsNone(result)
            else:self.assertEqual(result,code)
    def test_random_witness(self):
        g=np.random.default_rng(97)
        for i in range(500):
            mu=np.array([g.uniform(-1,1),-1.])
            sd=g.lognormal(0.,1.7,2)
            for n in (1,2):
                for k,(a,b,w,_) in enumerate(available(mu[-n:],sd[-n:]),1):
                    if b<=151:self.check(mu[-n:],sd[-n:],w,k)
