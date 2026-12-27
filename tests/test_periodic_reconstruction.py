import unittest
import numpy as np
from periodic_order import shortest_word,common_word,chronology,apply_word,forecast
from sparse_lags import expected
from bin_control import baseline
from periodic_scores import percycle
from binned_phase import orthogonal,call
from fixed_run_replay import physical,decomposition


class TestPeriodic(unittest.TestCase):
    def test_period_not_prespecified(self):
        for p in range(2,31):
            y=np.arange(7*p)%p==2%p
            np.testing.assert_array_equal(shortest_word(y),y[:p])
            np.testing.assert_array_equal(common_word([y,y]),y[:p])
            np.testing.assert_allclose(common_word([y,np.roll(y,1)]),[1./p])
        self.assertIsNone(shortest_word([1,0,1,0,1]))
        with self.assertRaises(ValueError):shortest_word([22,0,22,0])

    def test_recovery(self):
        rng=np.random.default_rng(555)
        t=np.r_[0,np.cumsum(rng.integers(24,27,119))]
        x=rng.normal(size=t.max()+200)
        a=baseline(x[t[:,None]+np.arange(200)],50)
        perm=rng.permutation(len(t))
        word=np.arange(10)==0
        z=forecast(a[perm],word)
        np.testing.assert_array_equal(z['route'],perm.argsort())
        np.testing.assert_array_equal(z['ticks'],t[perm])
        np.testing.assert_array_equal(z['vote'],(perm%10)==0)
        b=forecast(rng.normal(size=a.shape),word)
        self.assertIsNone(b['route'])
        np.testing.assert_allclose(b['vote'],.1)

    def test_unique_only(self):
        d=expected(np.array([0,25,50,75]),200)
        self.assertIsNotNone(chronology(d,4))
        faulty=d.copy();faulty[1,2]+=1
        self.assertIsNone(chronology(faulty,4))
        self.assertIsNone(chronology(np.array([[2,0,5],[1,0,8]]),3))
        self.assertIsNone(chronology(np.array([[2,0,7],[0,2,9]]),3))
        with self.assertRaises(ValueError):chronology(np.array([[0,0,5]]),2)

    def test_cycle_truth(self):
        a=np.arange(40)%10==0
        b=a.copy();b[0]=False
        self.assertTrue(np.isnan(percycle(a,b)[0]))
        np.testing.assert_array_equal(percycle(a,b)[1:],np.ones(3))
        np.testing.assert_allclose(percycle(np.zeros(40),a),.1)

    def test_preserves_erp(self):
        rng=np.random.default_rng(22)
        X=rng.normal(size=(42,96))
        w=rng.normal(size=96)
        Q=orthogonal(w);Z=X@Q
        np.testing.assert_allclose(X@w,Z@w,atol=1e-10,rtol=0)
        np.testing.assert_allclose(X@X.T,Z@Z.T,atol=1e-10,rtol=0)
        self.assertGreater(np.max(abs(X-Z)),1)

    def test_decomposition(self):
        rng=np.random.default_rng(487)
        g=physical(np.arange(600)*25)
        y=np.arange(600)%10==0
        e=rng.normal(size=600)
        r=decomposition(y,e,g,0*g,np.arange(1,6),np.arange(4))
        self.assertEqual(r['deviation_marginal'],0)
        self.assertAlmostEqual(r['actual_gain'],r['boundary_pair_contribution'])
        self.assertEqual(r['interior_pair_contribution'],0)
