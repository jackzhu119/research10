import unittest
import numpy as np
from command_gain import NAMES,learn,predict,contrast,credit


class Gain(unittest.TestCase):
    def test_access(self):
        u=np.repeat([0,1,2],12);h=np.zeros_like(u);t=np.tile(np.arange(12),3)
        y=t%4
        first=np.eye(4,dtype=bool)[(y+1)%4]
        win,a=learn(u,h,t,y,first)
        self.assertEqual(NAMES[win],'position')
        np.testing.assert_allclose(a,[.25,0,.25,1])
        p,s=predict(u,h,t,y,[4,4],[0,4],[1,1],first[:2])
        np.testing.assert_array_equal(s,[True,False])
        np.testing.assert_allclose(credit(p,[1,2]),[[.25,1,.25,1],[.25,1,.25,.25]])
        with self.assertRaises(ValueError):predict(u,h,t,y,[1,7],[0,0],[1,1],first[:2])
        with self.assertRaises(ValueError):learn(u,h,h,y,first)
        with self.assertRaises(ValueError):learn(u,h,t,y,first*False)
        with self.assertRaises(ValueError):learn(u,h,t,y+1,first)
        with self.assertRaises(ValueError):learn(u[:5],h[:5],t[:5],y[:5],first[:5])
        with self.assertRaises(ValueError):contrast(u,t,t)

    def test_matched(self):
        u=np.repeat([2,7,11],10);h=np.zeros_like(u);t=np.tile(np.arange(10),3)
        y=(u+t)%5
        f=np.eye(5,dtype=np.int8)[y]
        win,a=learn(u,h,t,y,f)
        self.assertEqual(NAMES[win],'first')
        self.assertEqual(a[win],1)
        d=contrast([0,1,1],[1,.5,0],[1,0,1])
        np.testing.assert_array_equal(d,[[1,1,0,0,0,0],[.25,.5,.5,-.25,.25,.5]])
        np.testing.assert_allclose(d[:,4]-d[:,5],d[:,3])

if __name__=='__main__':unittest.main()
