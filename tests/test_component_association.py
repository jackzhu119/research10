from unittest import TestCase
import numpy as np
from component_association import residual,compute,PARTS
from octave import signs

class Components(TestCase):
    def test_assignment(self):
        r=np.random.default_rng(56)
        y=np.resize([1,2,3,4],25)
        u=r.integers(0,5,25)
        w=residual(y,u)
        for k in (1,2,3,4):
            self.assertAlmostEqual(w[y==k].sum(),0.)
        f=r.normal(size=(25,3,6,8))
        a=f.sum(-1)
        z=np.arange(6)
        for basis,t,v in compute(w,dict(amplitude=a,fourier=f,cosine=f,low=a,high_log=a),z):
            j='BCD'.index(t)
            self.assertAlmostEqual(sum(v[b] for b in PARTS),v['total'])
            self.assertAlmostEqual(v['finite_difference'],0)
            s=a[:,j]@z
            sig=signs(y,u)
            ref=sum(np.dot((s[y==k]-s[y==k].mean()),sig[y==k]) for k in (1,2,3,4))/s.std()
            self.assertAlmostEqual(ref,v['total'])
