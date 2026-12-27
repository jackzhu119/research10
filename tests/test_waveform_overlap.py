import unittest
import numpy as np
from fractions import Fraction
from waveform_overlap import compatible,partition,intervals


def brute(x):
    lo,hi=intervals(x)
    a,b=map(lambda z:[[Fraction.from_float(float(t))for t in row]for row in z],(lo,hi))
    found=set()
    for i in range(len(x)):
        for j in range(len(x)):
            if i==j:continue
            for r in range(1,x.shape[1]-3):
                low=max(s-t for s,t in zip(a[i][r:],b[j]))
                high=min(s-t for s,t in zip(b[i][r:],a[j]))
                if low<=high:found.add((i,j,r))
    return found


class Overlaps(unittest.TestCase):
    def test_integer(self):
        rng=np.random.default_rng(5231)
        for k in range(40):
            g=rng.integers(6,16)
            t=rng.permutation(20)[:6]
            x=rng.normal(size=50)[t[:,None]+np.arange(g)]
            x-=x[:,:3].mean(1,keepdims=True)
            u=(x*2.**int(rng.integers(-125,100))).astype(np.float32)
            e=compatible(u)
            self.assertEqual(set(map(tuple,e)),brute(u))
            if k%5==0:
                for i,j,h in e:
                    z=compatible(u[[i,j]])
                    self.assertIn((0,1,h),set(map(tuple,z)))
        for x in [np.zeros((4,8)),np.ones((4,8)),np.tile([1.,2.],(4,4))]:
            x=x.astype(np.float32)
            self.assertEqual(set(map(tuple,compatible(x))),brute(x))
            self.assertTrue((partition(4,compatible(x))[1]<0).all())

    def test_graph(self):
        g,t=partition(6,[(1,0,2),(3,1,3),(3,0,5),(2,4,10)])
        np.testing.assert_array_equal(g,[0,0,1,0,1,2])
        np.testing.assert_array_equal(t,[5,3,0,0,10,0])
        a,b=partition(4,[(1,0,2),(3,1,3),(3,0,6)])
        np.testing.assert_array_equal(b,[-1,-1,0,-1])

    def test_checks(self):
        for shape in [(0,9),(1,13)]:
            self.assertEqual(compatible(np.zeros(shape,np.float32)).shape,(0,3))
        self.assertRaises(ValueError,compatible,np.zeros((5,6),float))
        self.assertRaises(ValueError,compatible,np.zeros((5,4),np.float32))
        self.assertRaises(ValueError,compatible,np.full((5,8),np.nan,np.float32))
