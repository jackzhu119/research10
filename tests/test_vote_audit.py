import unittest
import numpy as np
from vote_audit import audit,two_axes


class TestVoteAudit(unittest.TestCase):
    def test_array(self):
        rng=np.random.default_rng(812)
        for h in (2,4,6):
            a=np.eye(h,dtype=int)[np.stack(np.divmod(np.arange(h*h),h))].transpose(0,2,1).reshape(2*h,h*h)
            t=np.concatenate([a[rng.permutation(2*h)]for _ in range(6)])
            x=rng.normal(size=(5,len(t)))
            q=audit(t,x)
            self.assertTrue(q.rectangular)
            self.assertEqual(q.rank,2*(h-1))
            self.assertEqual(q.unique_masks,2*h)
            self.assertLess(q.direct_error,1.e-11)
            self.assertLess(q.max_margin_error,1.e-11)
            self.assertLess(q.max_posterior_error,1.e-12)
            self.assertFalse(q.ties_changed)
            np.testing.assert_allclose(q.energy.sum(0),(x**2).sum(1),rtol=1.e-11)
            np.testing.assert_array_equal(q.winners[0],q.winners[2])
            np.testing.assert_array_equal(q.candidate[0],q.candidate[1])
            np.testing.assert_allclose(q.scores[1]@t,q.scores[0]@t,rtol=0.,atol=1.e-12)
            self.assertGreater(np.max(abs(q.flash[0]-q.flash[2])),0)

    def test_exact_alias(self):
        q=audit(np.array([[0,0],[1,1],[0,0]]),[0.,1.,0.])
        self.assertFalse(q.rectangular)
        self.assertEqual(q.rank,0)
        np.testing.assert_array_equal(q.candidate,.5)
        np.testing.assert_array_equal(q.winners,.5)

    def test_nonrectangular(self):
        a=np.array([[1,0,1],[1,1,0],[0,1,1],[0,0,0]])
        q=audit(a,np.eye(4))
        self.assertFalse(q.rectangular)
        np.testing.assert_array_equal(q.scores[0],q.scores[1])
        self.assertEqual(q.rank,2)
        self.assertFalse(q.ties_changed)
        self.assertEqual(q.flash[0,0,1],.25)

    def test_invalid(self):
        with self.assertRaises(ValueError):audit(np.eye(2),[None,1])
        with self.assertRaises(ValueError):audit(np.array([[1,1],[0,1]]),[0.,1.])
