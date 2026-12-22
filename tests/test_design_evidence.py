import unittest
import numpy as np
from design_evidence import sweep,lower,controls,uniform
from design_finite import law,experiment

class Evidence(unittest.TestCase):
    def test_full(self):
        rng=np.random.default_rng(195)
        for m in [2,3,4]:
            b,k,p,pk=law(m)
            for j,y in enumerate(b):
                d=rng.normal(size=len(y))
                z=sweep(y,d,m,pk);a,_=lower(y,d,m)
                np.testing.assert_allclose(z['robust'],a,atol=1.e-12)
                np.testing.assert_allclose(z['probability'],p[j])
                mask=np.ones(len(b),bool)
                for t,q in enumerate(y):
                    r=p[mask]@b[mask,t]/p[mask].sum()
                    if t%2:r=1-r
                    self.assertAlmostEqual(z['aligned'][t],r)
                    if t==2:
                        u=sweep(y[:t+1],d[:t+1],m,pk)
                        for key in ['aligned','nominal','robust']:
                            np.testing.assert_allclose(z[key][:t+1],u[key])
                    mask&=b[:,t]==q
                np.testing.assert_allclose(sweep(y,d,m,controls(m)['uniform'])['nominal'],
                    uniform(y,d,m),atol=1.e-12)
    def test_degenerate(self):
        # For m=2 the last marginal is (5/8,3/8) under the finite shuffle.
        value=sum(p*9/(1+8*p) for p in (5/8,3/8))
        self.assertAlmostEqual(experiment(2,'last_only')[0]['batch_mean'],value)
        self.assertGreater(experiment(3,'parity')[0]['quota_mean'],1.)
        with self.assertRaises(ValueError):lower([1,1,1],[1,1,1],2)
    def test_strong(self):
        for m in [20,40]:
            rng=np.random.default_rng(m)
            y=rng.permutation(np.repeat([0,1],m));x=rng.normal(size=2*m)*150
            np.testing.assert_allclose(lower(y,x,m)[0],sweep(y,x,m)['robust'],atol=1.e-10)
