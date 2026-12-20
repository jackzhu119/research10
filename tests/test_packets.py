import unittest
import numpy as np
from packet_test import simulate,local,summary

class FiniteHistory(unittest.TestCase):
    def test_packet_engines(self):
        rng=np.random.default_rng(3221)
        y=np.resize(np.arange(1,5),75);rng.shuffle(y)
        n=rng.integers(1,152,75)
        x=[rng.normal(size=(steps,2)) for steps in n]
        u=rng.integers(0,5,75)
        for own in (False,True):
            draw,mu,sd=simulate(x,y,u,50,own,rng,100)
            self.assertEqual(draw.shape,(100,3,2))
            a,_,_=local(x,y,u,50,mu,sd,own)
            lock=a[a.axis==0] if not own else a
            self.assertTrue(lock.sign_term.eq(0).all())
            self.assertTrue(lock.reference_shift.eq(0).all())
            self.assertTrue((a.sign_term+a.competition==a.agreement).all())
    def test_frozen_exact_exchange(self):
        # Equal probability over all 4! permutations of tested directions.
        from itertools import permutations
        y=np.ones(4,int)
        z=[summary(y,np.array(a))[3]['k'].sum() for a in permutations([1,1,-1,0])]
        self.assertAlmostEqual(np.mean(z),0)
if __name__=='__main__':unittest.main()
