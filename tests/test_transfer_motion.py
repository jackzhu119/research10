import numpy as np
from unittest import TestCase
from transfer_motion import match,score

class PartialGrid(TestCase):
    def test_complete_differences(self):
        r=np.random.default_rng(61)
        x=r.normal(size=(97,62))
        v=x[:,[8,13]]@np.array([[1,-1],[-1,-1]])
        p=np.vstack([np.zeros((4,2)),v[:-1].cumsum(0)])
        d,y=match(x,p)
        self.assertEqual(len(y),95)
        np.testing.assert_allclose(d,np.diff(x[:-1],axis=0))
        np.testing.assert_allclose(y,abs(np.diff(v[:-1],axis=0)))
        q=score([(d,d[::-1],y,{})],(8,13))
        np.testing.assert_allclose(q[0,[1,3]],1.,atol=1e-10)
        p[9]=np.nan
        self.assertEqual(len(match(x,p)[0]),92)
