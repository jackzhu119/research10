import unittest
import numpy as np
from schedule_transfer import mixture,old_new
from external_clocks import canonical

class ScheduleTransfer(unittest.TestCase):
    def test_exact_draws(self):
        old=np.array([0,2,1,1,3,0,0,1,0,1]);new=np.array([1,1,2,0,1,0,1,0,0,1])
        z=np.array([1,1,2,-1,-2,2,2,-1,-1,1])
        d=[]
        for a in old[new==1]:
            for b in old[new==0]:
                t=z[old==a,None]-z[old==b]
                d.append(((t>0)+.5*(t==0)).mean())
        self.assertAlmostEqual(np.mean(d),mixture(old,new,z))
    def test_binary(self):
        old=np.tile([0,1],20);z=-old
        self.assertEqual(old_new(old,1-old,z)['donor'],100)
        self.assertEqual(old_new(old,old,z)['donor'],0)
        self.assertEqual(old_new(old,np.tile([0,0,1,1],10),z)['donor'],50)
        self.assertAlmostEqual(old_new(old,old,np.zeros_like(z))['actual'],50)
        self.assertTrue(np.isnan(old_new(old,old+2,z)['donor']))
    def test_order_not_affected_by_recoding(self):
        self.assertEqual(canonical([1,2,3,2,0]),canonical([3,4,5,4,1]))
        self.assertNotEqual(canonical([1,2,3,2,0]),canonical([3,4,5,3,1]))
