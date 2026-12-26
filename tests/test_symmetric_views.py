import sys,unittest
from pathlib import Path
from fractions import Fraction as Q
from itertools import product,combinations
from math import prod
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import symmetric_views as s
import harmonic_views as h
from symmetric_exact import certificate,sign_average
from gain_orientation import polar,residual,fifth,cubic

class Unbiased(unittest.TestCase):
    def test_boundary(self):
        for n in range(1,4):
            d=2**n
            self.assertRaises(ValueError,s.design,n,d)
            self.assertEqual(max(map(sum,certificate(n))),d)
            sign_average(n,d-1)
            self.assertEqual(s.mixed_difference(lambda t:t**(d-1),2,[1]*d),0)
    def test_random_matrix(self):
        rng=np.random.default_rng(310)
        z,E=rng.normal(size=(4,4,5))[0],rng.normal(size=(3,4,5))
        f=lambda x:fifth(residual(x))+x[0,0]**4+x[1,0]
        self.assertAlmostEqual(np.mean([s.evaluate(f,z+E*np.array(a)[:,None,None],5)
            for a in product((-1,1),repeat=3)]),f(z),places=10)
    def test_contractions(self):
        for d in (3,5):
            for n in range((d+1)//2,14):
                q=h.moments(n,d)
                self.assertEqual(q[''],1)
                for z,v in q.items():
                    a=list(map(int,z))+[0]*(n-len(z))
                    if z and all(i%2==0 for i in a):self.assertEqual(v,0)
                    for inc in (1,2):
                        if sum(a)>d-inc:continue
                        total=sum(q[h.key(a[:j]+[a[j]+inc]+a[j+1:])]for j in range(n))
                        self.assertEqual(total,v if inc==1 else 0)
    def test_variance(self):
        for d in (3,5):
            for n in list(range(d,15))+[30,50,100]:
                actual=h.norms(n,h.moments(n,d))
                control=h.norms(n,h.distinct(n,d))
                for i in range(3):self.assertEqual(actual[i],control[i])
                for i in range(3,d+1):self.assertLess(actual[i],control[i])
    def test_construction(self):
        for n in (3,4,5,6):
            target=h.moments(n,5)
            w=h.lattice(n,5,target)
            for k,u in target.items():
                a=list(map(int,k))+[0]*(n-len(k))
                self.assertEqual(sum(c*sum(prod(Q(i,5)**j for i,j in zip(v,a)) for v in h.assignments(n,b))
                                     for b,c in w.items()),u)
    def test_evaluation(self):
        rng=np.random.default_rng(119)
        z=residual(rng.normal(size=(7,5,6,4)))
        methods=[h.distinct(5,5),h.subsample(5,3,h.simple()),h.moments(5,5)]
        a=h.ensemble(z,fifth,h.compiled(5,5,methods))
        np.testing.assert_allclose(a[:,0],polar(z,5),atol=5.e-13)
        b=[s.evaluate(fifth,z[:,i].swapaxes(0,1),5)for i in combinations(range(5),3)]
        np.testing.assert_allclose(a[:,1],np.mean(b,axis=0),atol=5.e-13)
        np.testing.assert_allclose(h.ensemble(z,cubic,h.compiled(5,3,[h.distinct(5,3)]))[:,0],
            np.mean([polar(z[:,i],3)for i in combinations(range(5),3)],axis=0),atol=1.e-13)
    def test_asymmetric(self):
        # Two independent errors -1,2 with probabilities 2/3,1/3.
        samples=[-1,-1,2]
        self.assertNotEqual(np.mean([s.evaluate(lambda x:x**3,u,3)for u in product(samples,repeat=2)]),0)
if __name__=='__main__':unittest.main()
