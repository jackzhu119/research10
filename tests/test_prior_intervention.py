import unittest
from itertools import permutations
import numpy as np
from path_forecast import online
from prior_intervention import transform,many

class Transformed(unittest.TestCase):
    def test_all(self):
        rng=np.random.default_rng(194)
        lib=np.array([[1,2,0,1,2,0],[0,1,2,2,1,0],[1,2,0,1,2,0]])
        n=(2,2,2)
        x=rng.normal(size=(2,6,3))
        prior=online(x,n,lib)['quota']
        for kind in ['name','phase']:
            b,_=transform(lib,3,kind)
            self.assertTrue(np.array_equal(b[0],lib))
            a,m=many(x,prior,b)
            for i,bank in enumerate(b):
                direct=online(x,n,bank)['mixture']
                for k in a:np.testing.assert_allclose(a[k][i],direct[k],atol=1.e-11)
            joint=online(x,n,np.concatenate(b))['mixture']
            for k in m:np.testing.assert_allclose(m[k][0],joint[k],atol=1.e-11)
            self.assertGreater(abs(m['past'][0]-a['past'].mean(0)).max(),1.e-4)
