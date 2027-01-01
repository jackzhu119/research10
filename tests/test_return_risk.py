import unittest
import numpy as np
from return_risk import changes,permute_changes


class ReturnRisk(unittest.TestCase):
    def test_common(self):
        p=np.array([[[[0.,1.]],[[1.,0.]]]]*4)
        r=changes(p,p)
        self.assertEqual(r['repeat_gain'].mean(),1)
        self.assertEqual(r['known_gain'].mean(),1)
        self.assertEqual(r['individual'].mean(),0)
        self.assertEqual(permute_changes(p,p,50)['p_permutation'],1)

    def test_dual(self):
        p=np.array([[[[.2,.7]],[[.6,.4]]],[[[.8,.2]],[[.4,.5]]]])
        r=changes(p,p)
        self.assertAlmostEqual(r['common'].mean(),0)
        self.assertAlmostEqual(r['individual'].mean(),.125)
        self.assertAlmostEqual(r['repeat_gain'].mean(),.125)
        np.testing.assert_allclose(r['updated_risk'],p[:,1])
        self.assertAlmostEqual(permute_changes(p,p,100)['residual'],.125)
        self.assertEqual(permute_changes(p,1-p,100)['p_permutation'],1)
        self.assertAlmostEqual(changes(p,1-p)['product'].mean(),-.125)

    def test_changes(self):
        rng=np.random.default_rng(42)
        p,e=rng.random((2,12,2,2,2))
        r=changes(p,e)
        self.assertLessEqual(r['updated_risk'].max(),1)
        self.assertGreaterEqual(r['updated_risk'].min(),0)
        np.testing.assert_allclose(r['product'],r['crossed']-r['matched'])
        self.assertAlmostEqual(permute_changes(p,e,202)['residual'],r['individual'].mean())
        perm=np.arange(12)[::-1]
        self.assertAlmostEqual(changes(p[perm],e[perm])['repeat_gain'].mean(),r['repeat_gain'].mean())
        self.assertEqual(permute_changes(p,e,2500),permute_changes(p,e,2500))

    def test_invalid(self):
        q=np.zeros((1,2,1,2))
        for x in (q+np.nan,q+2,q-1,[],q[0],q[:0],q[:,:1],q[:,:,:,:1]):
            with self.assertRaises(ValueError):changes(x,x)
        with self.assertRaises(ValueError):permute_changes(q,q,50)
        with self.assertRaises(ValueError):changes(q,np.tile(q,(2,1,1,1)))
