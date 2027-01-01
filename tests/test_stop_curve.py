import itertools
import numpy as np
import unittest
from stop_curve import curve,matched

class StopCurve(unittest.TestCase):

    def test_finite_curves(self):
        v=[[0,1],[.9,.2,0],[1,.3,1,0,1]]
        r=curve(v,9)
        for i in range(9):
            alive=[u[i] for u in v if len(u)>i]
            assert r["at_risk"][i]==len(alive)
            self.assertAlmostEqual(r["frozen"][i],np.mean([u[min(i,len(u)-1)]for u in v]))
            if alive:
                self.assertAlmostEqual(r["active"][i],np.mean(alive))
                self.assertAlmostEqual(r["shift"][i],r["frozen"][i]-r["active"][i])
            else:assert np.isnan(r["active"][i])
            completions=[np.mean(alive+list(x))for x in itertools.product([0,1],repeat=3-len(alive))]
            self.assertAlmostEqual(min(completions),r['lower'][i])
            self.assertAlmostEqual(max(completions),r['upper'][i])


    def test_same_length_stops_are_not_controls(self):
        v=[[1,1],[0,1],[1,0,1],[1,1,0,1]]
        r=matched(v,0)
        np.testing.assert_allclose(r['continuing'],[.5,.5,0,np.nan])
        np.testing.assert_array_equal(r["pairs"],[2,2,1,0])
        np.testing.assert_allclose(matched(v,1)['difference'],[0,-1,-1,np.nan])
        assert np.isnan(matched(v,7)['difference']).all()


    def test_exact_random_panels(self):
        rand=np.random.default_rng(761)
        for _ in range(50):
            a=[rand.random(t)for t in rand.integers(1,20,size=12)]
            for lag in [0,2,6]:
                r=matched(a,lag)
                for i,x in enumerate(a):
                    peers=[u[len(x)-lag-1]for u in a if len(u)>len(x) and len(x)>lag]
                    if peers:
                        self.assertAlmostEqual(r['difference'][i],x[-lag-1]-np.mean(peers))
                    else:assert np.isnan(r['difference'][i])


    def test_input(self):
        for x in [[],[[]],[[-.1]],[[2]],[[np.nan]],[["1"]],[[[1]]]]:
            with self.assertRaises(ValueError):matched(x,1)
            with self.assertRaises(ValueError):curve(x)


    def test_interval_validation(self):
        with self.assertRaises(ValueError):curve([[1,0]],1)
        with self.assertRaises(ValueError):matched([[1,0]],True)
        with self.assertRaises(ValueError):matched([[0]],-1)
