import unittest
import numpy as np
from moment_forecast import features,decompose
from clock_exit import Epochs

class Tests(unittest.TestCase):
    def test_reference_alignment(self):
        rng=np.random.default_rng(77)
        n=rng.integers(42,140,75);xs=[rng.normal(size=(k,1)) for k in n]
        a=Epochs(np.repeat([1,2,3],25),1+np.arange(75)%2,n,xs,0,1)
        pre=rng.normal(size=(len(n),3,1))
        def generate():return features(a,pre,('carry','H',750),3,0)[1]
        t=generate()
        self.assertEqual(t.Matched.iloc[0],t.Frozen.iloc[0])
        j=55;past=np.concatenate(xs[:j])[-1500:]
        v=np.arcsinh((pre[j,2,0]-past.mean())/past.std())
        self.assertAlmostEqual(t.Recent.iloc[5],-v)
        pair=np.stack([np.concatenate(xs[k:j:2])[-750:] for k in range(2)])
        u=np.arcsinh((pre[j,2,0]-pair.mean())/pair.std())
        self.assertAlmostEqual(t.Matched.iloc[5],-u)
        xs[j][:]=700
        np.testing.assert_allclose(generate().iloc[:6],t.iloc[:6],atol=1.e-12)

    def test_two_factor(self):
        z={'Pilot':7,'Pilot_new_zero':4,'Pilot_new_sd':5,'Matched':1}
        d=decompose(z,'Pilot')
        self.assertEqual(d['zero'],3.5)
        self.assertEqual(d['scale'],2.5)
