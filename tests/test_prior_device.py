import numpy as np
import unittest
from prior_device import windows,Bank,split_prompts


class Output(unittest.TestCase):
    def test_simple(self):
        f=[(0,1,2,3,0),(0,1,2,2,1),(0,1,2,3,0)]
        b=Bank(4,windows(f,4))
        self.assertEqual(b.n.tolist(),[2,1,1,2])
        np.testing.assert_array_equal(b.forecast([0,1,2]),[0,0,0,1])
        np.testing.assert_array_equal(b.forecast([2,0,1]),[.5,0,0,.5])
        np.testing.assert_array_equal(b.constrained([2,0,1],[0,1,4,4]),[0,0,.5,.5])
        self.assertEqual(b.previous((0,1,2))['supported'],1)
        self.assertEqual(list(split_prompts(f))[0],(f[0],2,[f[1]]))
        with self.assertRaises(ValueError):b.previous([1,2,3,1])
        with self.assertRaises(ValueError):b.constrained([0,0,0],[1,np.nan,0,0])
        with self.assertRaises(ValueError):windows([[1,2,3,5]],4)
        with self.assertRaises(ValueError):Bank(4,[])

    def test_matched(self):
        rng=np.random.default_rng(778)
        for k in [2,3,5]:
            row=lambda:tuple(rng.integers(k,size=3))
            for _ in range(25):
                z=windows(rng.integers(k,size=(7,6)),k)
                b=Bank(k,z);i=rng.integers(len(z))
                a,y=z[i]
                for x,t in [(a,a),(a,row()),(row(),a),(row(),row())]:
                    literal=[]
                    for j,(_,r)in enumerate(z):
                        if y!=r:continue
                        q=z.copy();q[j]=(t,y)
                        m=Bank(k,q);np.testing.assert_array_equal(m.n,b.n)
                        literal.append(m.forecast(x))
                    np.testing.assert_allclose(b.matched(x,t,y),np.mean(literal,axis=0),rtol=0,atol=1.e-13)
