import numpy as np
import unittest,pandas as pd
from motion_ranks import correlations
from iackd_motion import speed

class MotionTest(unittest.TestCase):
    def test_within_cell_only(self):
        d=pd.DataFrame(dict(person=1,cell=[1,1,1,2,2,3],x=[1,1,3,-2,-3,4],y=[6,6,2,-30,-28,800]))
        r=correlations(d,['person','cell'],{'r':('x','y')})
        self.assertAlmostEqual(r.r.item(),-1.)
    def test_velocity_scale_and_nan(self):
        t=np.arange(1200)/100;x=t*7+28
        z=speed(t,x,np.array([3.,6.,11.5]))
        np.testing.assert_allclose(z[:2],7,atol=1e-6)
        self.assertTrue(np.isnan(z[-1]).all())
