import unittest
import numpy as np
from fold_counterbalance import allocate,forecast,assess,simplex
from counter_schedule import observed,references
from position_plan import assign


class Folds(unittest.TestCase):
    def test_complete_balance(self):
        x=np.tile(np.arange(4),(8,1))
        y=assign(x,731)
        idx=np.arange(8)
        q=forecast(x,idx)
        self.assertEqual(q['global_v'],0)
        self.assertEqual(q['protected_v'],6)
        self.assertEqual(q['global_brier_bound'],.75)
        r=assess(y,idx,global_slope=q['global_slope'])
        self.assertEqual(r['reflected_credit'],1)
        self.assertEqual(r['peer_credit'],0)
        self.assertEqual(r['public_brier'],0)
        self.assertEqual(r['prior_brier'],.75)
        self.assertEqual(forecast(x,idx%2)['protected_v'],0)
        a=allocate(x,idx%2,731)
        self.assertEqual(observed(a)['information'],0)
        self.assertEqual(assess(a,idx%2)['reflected_credit'],.25)

    def test_multiset(self):
        x=np.array([list(t)for t in ('abcd','abbd','cccb','aaab','caaa','bcbb','ZZZZ')])
        f=np.array(list('aabbccd'))
        z=forecast(x,f)
        a=allocate(x,f,734)
        self.assertTrue(np.array_equal(a,allocate(x,f,734)))
        np.testing.assert_array_equal(np.sort(a),np.sort(x))
        for i in set(f):
            d=a[f==i]
            for t in np.unique(d):self.assertLessEqual(np.ptp((d==t).sum(0)),1)
        self.assertAlmostEqual(assess(a,f)['Z'],z['protected_v'])
        self.assertAlmostEqual(references(x)['independent_information'],z['independent_bits'])
        self.assertLessEqual(z['global_v'],z['protected_v'])
        self.assertLessEqual(z['protected_v'],z['independent_v'])
        self.assertAlmostEqual(forecast(x,np.arange(len(x)))['protected_v'],z['independent_v'])

    def test_indivisible_runs(self):
        x=np.arange(8*3*2).reshape(8,3,2)%7
        f=np.arange(8)%3
        a=allocate(x,f,17)
        for u,v in zip(a,x):self.assertCountEqual(map(tuple,u),map(tuple,v))
        c=forecast(x,f)
        self.assertTrue(c['protected_bits']<=c['independent_bits']+1.e-12)
        self.assertAlmostEqual(c['protected_v'],assess(a,f)['Z'])

    def test_known_example(self):
        x=np.tile(np.arange(4),(9,1))
        f=np.arange(9)
        z=forecast(x,f)
        self.assertEqual(z['global_v'],.75)
        self.assertEqual(z['global_slope'],.5)
        self.assertAlmostEqual(z['global_brier_bound'],1/3)
        a=assess(assign(x,19),f,global_slope=z['global_slope'])
        self.assertAlmostEqual(a['reflected_credit'],.75)

    def test_constant_and_unseen(self):
        for x in [np.zeros((4,1),int),np.full((3,5),'X')]:
            q=forecast(x,np.arange(len(x)))
            self.assertEqual(q['protected_bits'],0.)
            self.assertEqual(q['global_brier_bound'],0.)
        x=np.array([[0,1],[0,1],[2,2]])
        r=assess(x,[0,0,1])
        for k in ('prior','peer','reflected'):
            self.assertEqual(r[k+'_credit'],0.)

    def test_projection(self):
        x=np.array([[.5,.3,.2],[.3,1.,-.3],[1,1,1]])
        np.testing.assert_allclose(simplex(x),[x[0],[.15,.85,0],[1/3]*3],atol=1.e-14)
        for v in [[.1,np.nan],[],[np.inf]]:
            with self.assertRaises(ValueError):simplex(v)

    def test_random(self):
        rng=np.random.default_rng(731)
        for t in range(18):
            n=3+t%10
            x=rng.integers(2+t%7,size=(n,2+t%8))
            y=assign(x,t)
            f=rng.permutation(n)%(2+t%(n-1))
            q=forecast(x,f)
            r=assess(y,f,global_slope=q['global_slope'])
            self.assertGreaterEqual(r['public_gain']+1e-12,q['global_brier_bound'])
            self.assertAlmostEqual(r['V'],q['global_v'])

    def test_invalid(self):
        x=[[0,0],[1,0]]
        for f in ([0,0],[0],[0.,1.],['a',''],[[1,2]]):
            for fn in (allocate,forecast,assess):
                with self.assertRaises(ValueError):fn(x,f)
        with self.assertRaises(ValueError):assess(x,[0,1],global_slope=-1)
