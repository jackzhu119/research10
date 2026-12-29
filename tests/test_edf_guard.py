import unittest
import numpy as np
from edf_guard import encode,decode,limits,outward,audit


class EdfIntegrity(unittest.TestCase):
    def test_restriction_commutes(self):
        rng=np.random.default_rng(594)
        z=rng.standard_normal(size=(12,2000))*np.geomspace(.01,2000,12)[:,None]
        z[-1]=200000*np.sin(np.arange(2000))
        z[-2]=0
        keep=[2,1,4,7,9,10]
        a,l,h=encode(z)
        b,ll,hh=encode(z[keep])
        np.testing.assert_array_equal(a[keep],b)
        self.assertEqual(ll,[l[i]for i in keep])
        self.assertEqual(hh,[h[i]for i in keep])
        step=(np.array(h,float)-np.array(l,float))/65534
        self.assertTrue((np.max(abs(decode(a,l,h)-z),axis=1)<=step*.5000001).all())
        self.assertTrue(all(len(x)<=8 for x in l+h))
        self.assertFalse(np.array_equal(encode(z,True)[0][keep],encode(z[keep],True)[0]))
        info=audit(z)
        self.assertGreater(info['shared_to_independent'][0],1000.)

    def test_metadata(self):
        for x in (0.,.003,-.003,123456.7,1.234567e-9,-15.,-32513.65,475414.093,-999999.9):
            self.assertLessEqual(float(outward(x,False)),x)
            self.assertGreaterEqual(float(outward(x,True)),x)
        with self.assertRaises(ValueError):outward(1.e12,True)
        with self.assertRaises(ValueError):encode(np.array([[0.,np.nan]]))
        with self.assertRaises(ValueError):decode(np.array([[40000]]),[0],[1])
        with self.assertRaises(ValueError):decode(np.array([[2000]]),[0],[0])


if __name__=='__main__':unittest.main()
