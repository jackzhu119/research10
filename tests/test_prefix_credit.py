import unittest
import numpy as np
from itertools import permutations,product
from prefix_credit import assignment_success,starts,scores,replay,envelope


class Feedback(unittest.TestCase):
    def test_permanent(self):
        rng=np.random.default_rng(782)
        for n in range(1,8):
            x=rng.integers(0,2,size=(11,n,n))
            x[0]=np.eye(n);x[1]=1;x[2]=0
            direct=np.mean([x[:,np.arange(n),p].all(-1)for p in permutations(range(n))],axis=0)
            np.testing.assert_allclose(assignment_success(x),direct,rtol=0,atol=1.e-13)
        with self.assertRaises(ValueError):assignment_success([[1,1]])
        with self.assertRaises(ValueError):assignment_success([[.7]])
        with self.assertRaises(ValueError):assignment_success(np.zeros((17,17),int))

    def test_unknown(self):
        a=np.array([[2.,1.],[2.,1.],[2.,1.]])
        p={'':np.array([-3.,0.]),'A':np.array([0.,0.])}
        q,b=replay(a,p,'AB')
        np.testing.assert_array_equal(b,[1,0,0])
        np.testing.assert_array_equal(q,[1,0,0])
        z=envelope(q==0,b)
        self.assertEqual(z['lower'],0.)
        self.assertEqual(z['upper'],2/3)
        np.testing.assert_array_equal(replay(a,p,'AB',np.array([0,1,1]))[1],[1,1,0])
        with self.assertRaises(ValueError):envelope(q==0,np.array([False,True,False]))
        with self.assertRaises(ValueError):starts([1,0,2])
        with self.assertRaises(ValueError):replay(a,p,'ABA')
        with self.assertRaises(ValueError):replay(a,p,'AB',np.array([0,1,2]))
        with self.assertRaises(ValueError):scores(a,a[None],[0,0])

    def test_identification(self):
        rng=np.random.default_rng(783)
        for _ in range(40):
            a=rng.normal(size=(5,3));alphabet='ABC'
            p={''.join(j):rng.normal(size=3)for i in range(len(a))for j in product(alphabet,repeat=i)}
            y=rng.integers(3,size=len(a))
            v=''.join(alphabet[j]for j in y)
            q={v[:i]:p[v[:i]]for i in range(len(a))}
            teacher=np.stack(list(q.values()))
            z,_=scores(a,teacher[None],y)
            exact,_=replay(a,p,alphabet)
            default,known=replay(a,q,alphabet)
            for out in [exact,default]:
                for k in ['full','prefix','useful']:
                    self.assertEqual(z[k][0],starts(out==y)[k])
            bounds=envelope(default==y,known)
            self.assertLessEqual(bounds['lower'],(exact==y).mean())
            self.assertGreaterEqual(bounds['upper'],(exact==y).mean())
