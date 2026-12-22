import unittest
import numpy as np
from phase_donors import donors

class Matched(unittest.TestCase):
    def test_enumeration(self):
        y=np.array([1,0,1,0,0]);a=np.array([-1,0,2,0,-2.]);r=np.array([1,0,0,-3,-3.])
        m=donors(y,a,r)
        for i,v in enumerate(y):
            def mean(cond):
                return np.mean([.5+.5*np.sign((a[i]+r[j])*(2*v-1)) for j in range(len(y)) if i!=j and y[j]==cond])
            self.assertEqual(m['matched'][i],mean(v))
            self.assertEqual(m['neutral'][i],(mean(0)+mean(1))/2)
        with self.assertRaises(ValueError):donors(y[:2],a[:2],r[:2])
