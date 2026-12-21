import unittest
import numpy as np
from direct_blocks import split_record
from direct_validation import affine,modes
from native_signal import Axes

class DirectTest(unittest.TestCase):
    def test_coding(self):
        rng=np.random.default_rng(119);n=18*6
        runs=1+np.arange(n)//6
        tasks=1+(runs-1)//6
        lab=np.where(tasks==3,1+np.arange(n)%4,1+np.arange(n)%2+2*(tasks==2))
        k=np.column_stack([np.arange(n),tasks,runs,np.arange(n),lab,lab,np.full(n,800),np.zeros(n,int)])
        a=np.exp(rng.normal(size=(20*n,2)))
        knots=rng.random((n*20,2))
        blocks=list(split_record(1,1,dict(keys=k,amp=a,first=knots[::20],knots=knots)))
        self.assertEqual(len(blocks),6)
        for i,b in enumerate(blocks):
            self.assertEqual(b.group,1+i%2)
            e=b.active;self.assertEqual(len(e.n),18)
            np.testing.assert_array_equal(b.actual,e.command)
            self.assertEqual(len(b.first().packets),6)
            m,index=modes(e,b.route)
            mu,sd=affine(m,index['carry'])
            h=Axes(route=b.route)
            for j,(q,y) in enumerate(zip(e.x,e.command,strict=True)):
                np.testing.assert_allclose(np.column_stack([mu[j],sd[j]]),h.affine(),rtol=1e-10)
                h.consume(y,q)
