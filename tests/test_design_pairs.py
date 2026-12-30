import unittest
import itertools
import numpy as np
from design_pairs import evaluate,orientations,report


class BalanceTest(unittest.TestCase):
    def test_all_orders_and_weights(self):
        x=np.array([[1,1,1,0,0],[0,1,0,0,0],[1,0,0,0,1],[0,0,1,1,0]])
        orders=list(itertools.permutations(range(4)))+[(0,1,1,0),(1,1,1,1)]
        for prior in (np.ones(5),np.arange(1,6),np.arange(5)):
            p=prior/prior.sum()
            results=evaluate(x,np.array(orders),p)
            a,w=orientations(x,p)
            np.testing.assert_allclose(a*w,(a*w).T,atol=1.e-14)
            self.assertTrue(((w>=0)&(w<=2)).all())
            self.assertEqual(w[0,1],0.)
            np.testing.assert_allclose(results['hits'][1]@p,.5*(results['mass'][1]@p),atol=1.e-12)
            for i,j in itertools.combinations(range(4),2):
                b,d=a[i,j],a[j,i]
                if b*d==0:continue
                # Check least quadratic perturbation over feasible weights.
                def cost(t):return b*(t/b-1)**2+d*(t/d-1)**2
                self.assertLessEqual(cost(b*w[i,j]),cost(np.linspace(0,b+d,1001)).min()+1.e-12)

    def test_brute_force(self):
        rng=np.random.default_rng(641)
        for k in range(3,10):
            x=rng.integers(2,size=(9,k))
            v=rng.integers(-2,3,size=(3,9))
            t=evaluate(x,v)
            r=np.zeros_like(t['hits']);d=np.zeros_like(t['mass'])
            for y in range(k):
                for i in np.where(x[:,y])[0]:
                    for j in np.where(~x[:,y].astype(bool))[0]:
                        a=(x[i]>x[j]).sum();b=(x[j]>x[i]).sum()
                        q=np.array([1.,2*b/(a+b),float(a==b)])
                        d[:,y]+=q
                        r[:,:,y]+=q[:,None]*((v[:,i]>v[:,j])+.5*(v[:,i]==v[:,j]))
            np.testing.assert_allclose(t['hits'],r)
            np.testing.assert_allclose(t['mass'],d)
            np.testing.assert_allclose(t['mass'][1].sum(),2*t['hits'][1].sum(1))

    def test_stable_equal_and_noncomparison(self):
        x=np.array([[1,0,0],[1,0,0],[0,1,0]])
        v=np.array([[4.,1.,1.],[1.,4.,5.]])
        m=evaluate(x,v)
        for z in m.values():
            np.testing.assert_array_equal(z,np.broadcast_to(z[0],z.shape))
        u=report(x[None],v[None],[2])
        self.assertIsNone(u['original']['auc'])
        self.assertEqual(u['same_size']['unsupported'],1)
        for bad in ([0,0,0],[1,2,-1],[2,1],[1,float('nan'),2],[0,1,1]):
            with self.assertRaises(ValueError):report(x[None],v[None],[0],bad)
        with self.assertRaises(ValueError):report(x[None],v[None],[-1])
        with self.assertRaises(ValueError):report(x[None],v[None],[1.])

    def test_any_fixed_size_rule(self):
        rng=np.random.default_rng(641)
        x=rng.integers(2,size=(70,17))
        size=x.sum(1)
        jitter=rng.integers(-3,4,len(size))
        r=evaluate(x,np.array([size,jitter,100*size+jitter]))
        np.testing.assert_allclose(2*r['hits'][2,0],r['mass'][2])
        np.testing.assert_array_equal(r['hits'][2,1],r['hits'][2,2])
