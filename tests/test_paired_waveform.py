import unittest
import numpy as np
from paired_waveform import reflect, audit_reflection, paired_white


class PairWaveTest(unittest.TestCase):
    def test_involution(self):
        rng=np.random.default_rng(477)
        x=rng.normal(size=(16,5,4))
        c=np.array([1,2,2,10,10,10]+[23]*10)
        y=reflect(x,c)
        for j in set(c):
            a=x[c==j].reshape(sum(c==j),-1)
            b=y[c==j].reshape(sum(c==j),-1)
            np.testing.assert_allclose(a.mean(0),b.mean(0),atol=1.e-14)
            np.testing.assert_allclose(a.T@a,b.T@b,atol=1.e-14)
        np.testing.assert_allclose(x,reflect(y,c),atol=1.e-14)
        self.assertLess(max(audit_reflection(x,y,c).values()),1.e-13)
        self.assertGreater(audit_reflection(x,2*y,c)['moment_probes'],.01)
        np.testing.assert_allclose(y[1],x[2],atol=1.e-14)
        self.assertTrue(np.all(y[0]==x[0]))
        self.assertGreater(np.linalg.norm(x-y),.1)
        p=rng.permutation(len(x))
        np.testing.assert_allclose(y[p],reflect(x[p],c[p]),atol=1.e-14)
        np.testing.assert_allclose(y,reflect(x,3*c+6))

    def test_clock_equality(self):
        t=np.array([6,8,10,18,20,34])
        a,b,order=paired_white(t,7,3,seed=12)
        for i in range(3):
            times=(t[order,None]+np.arange(7)).ravel()
            z=a[:,:,i].ravel()
            np.testing.assert_equal(times[:,None]==times,z[:,None]==z)
        self.assertEqual(b.size,len(np.unique(b)))
        self.assertTrue(np.isin(a,b).all())
        q=paired_white(t+637,7,3,seed=12)
        for x,y in zip((a,b,order),q):np.testing.assert_equal(x,y)

    def test_invalid(self):
        for t in [[],[3,3],[3,1],[1.,2.],[-1,0]]:
            with self.assertRaises(ValueError):paired_white(t,8,2,1)
        with self.assertRaises(ValueError):paired_white([1,2],0,2,1)
        for a,c in [(np.zeros(0),[]),(np.zeros((2,3)),[0]),
                    (np.ones((1,4))*np.nan,[1]),(np.ones((2,3)),[0.,1.])]:
            with self.assertRaises(ValueError):reflect(a,c)
        with self.assertRaises(ValueError):audit_reflection(np.zeros((2,4)),np.ones((2,4)),[0,1])
        self.assertLess(max(audit_reflection(np.zeros((3,5)),np.zeros((3,5)),[0,0,0]).values()),1.e-14)


if __name__=='__main__':unittest.main()
