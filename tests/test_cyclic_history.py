import unittest,itertools
import numpy as np
from cyclic_history import alignment,history,probe,split_max,ranks


class Hidden(unittest.TestCase):
    def test_rotated_schedule_and_absence(self):
        p=np.eye(8);a=p[[1,2,3]][None]
        u=history(p,a);v=history(np.roll(p,2,0),a)
        np.testing.assert_array_equal(u['ordered'],v['ordered'])
        np.testing.assert_allclose(u['marginal'],.125)
        np.testing.assert_allclose(u['ordered'],p[[4]])
        w=probe(p,a,np.full((1,8),-88.))
        np.testing.assert_array_equal(w['ordered'],u['ordered'])
        self.assertGreater(u['ordered'][0,4],u['reordered'][0,4])

    def test_direct(self):
        g=np.random.default_rng(19)
        for k in (3,8):
            p=g.integers(0,4,size=(9,k))+1;p=p/p.sum(1,keepdims=True)
            u=g.normal(size=(10,3,k))
            s,a=alignment(p,u)
            v=ranks(u)
            for i,r in enumerate(v):
                for h,w in enumerate(itertools.permutations(range(3))):
                    direct=np.array([sum(r[j]@p[(b-3+ix)%9]for ix,j in enumerate(w))for b in range(9)])
                    if not h:np.testing.assert_allclose(direct,s[i])
                    np.testing.assert_array_equal(split_max(split_max(direct)@p),a[i,h])

    def test_unknown_and_invalid(self):
        x=np.ones((2,3,5))
        self.assertTrue(np.allclose(history(np.eye(5),x)['ordered'],.2))
        for p in [np.ones((5,5)),np.eye(3),np.eye(4),np.eye(5)*np.nan]:
            with self.assertRaises(ValueError):history(p,x)
        with self.assertRaises(ValueError):history(np.eye(5),x[:,:2])
