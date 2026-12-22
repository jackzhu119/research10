from reference_assay import *
import unittest
class Assay(unittest.TestCase):
    def test_raw_ties(self):
        x=np.zeros((9,7));y=np.arange(9)%3
        np.testing.assert_allclose(credit(x,y,x,y),np.full(9,1/3))
    def test_band(self):
        x=np.zeros((4,1500));x[0]=511.1234
        x[1]=np.sin(2*np.pi*22*np.arange(1500)/500)
        y=powers(x,np.array([1,0,1,1],bool),0,1)
        self.assertAlmostEqual(y[1,3],.5/16)
        self.assertAlmostEqual(y[3,3],.5*9/16)
        np.testing.assert_allclose(y[5],0.)
