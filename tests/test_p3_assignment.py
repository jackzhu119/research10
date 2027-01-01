from itertools import permutations
import unittest
import numpy as np
from assignment_audit import constraints,options,votes,certify,credit


class TestAssignmentAudit(unittest.TestCase):
    def test_guarantees(self):
        c=np.array([[8,6,9],[6,8,8],[7,8,8]])
        z=certify(c,8)
        self.assertEqual((z['paths'],z['forced']),(2,1))
        self.assertAlmostEqual(z['uniform_worst'],2/3)
        self.assertAlmostEqual(z['min_any_feasible'],1/3)
        w,_=options(3,3)
        P=votes(np.zeros_like(c),constraints(c,8),True)
        for y in w[constraints(c,8)]:
            self.assertEqual(credit(P['count'],y,3),(2/3,.5))
            self.assertAlmostEqual(credit(P['placebo_neural'],y,3)[0],1/3)

    def test_brute_force(self):
        rng=np.random.default_rng(478)
        for n,k in [(2,4),(4,4),(5,5)]:
            x=rng.integers(-3,4,size=(n,k))
            c=rng.integers(6,9,size=x.shape)
            c[np.arange(n),np.arange(n)]=8
            ok=constraints(c,8)
            V=votes(x,ok,True)
            vals=[]
            words=list(permutations(range(k),n))
            for p in permutations(range(k)):
                z=np.array([sum(x[j,p[r]]for j,r in enumerate(seq))for seq in words])
                s=np.array([all(c[j,r]==8 for j,r in enumerate(q)) for q in words])
                np.testing.assert_equal(ok,s)
                ties=s&(z==np.max(z[s]))
                vals.append(ties/ties.sum())
            np.testing.assert_allclose(V['joint'],vals[0])
            np.testing.assert_allclose(V['placebo_joint'],np.mean(vals,axis=0))
            np.testing.assert_allclose(V['placebo_neural'],np.ones(len(ok))/len(ok))
            cert=certify(c,8)
            actual=np.array([credit(V['count'],np.array(word),k)[0] for word in np.asarray(words)[ok]])
            self.assertAlmostEqual(cert['uniform_worst'],actual.min())

    def test_no_path(self):
        with self.assertRaises(ValueError):constraints(np.array([[8,6],[8,7]]),8)
        with self.assertRaises(ValueError):constraints(np.array([[-1,0],[0,0]]),8)
        with self.assertRaises(ValueError):constraints(np.ones((4,3),int),1)
        with self.assertRaises(ValueError):votes(np.ones((2,2)),np.zeros(2,bool))
        with self.assertRaises(ValueError):credit([.5,.5],[1,1],2)

    def test_balanced(self):
        c=np.full((5,5),8)
        z=certify(c,8)
        self.assertEqual(z['paths'],120)
        self.assertAlmostEqual(z['uniform_worst'],.2)
        P=votes(np.eye(5),constraints(c,8),True)
        self.assertTrue(np.array_equal(P['neural'],P['joint']))
        self.assertTrue(np.array_equal(P['placebo_neural'],P['placebo_joint']))
