import unittest
import numpy as np
from paired_choices import predict,evaluate,example,orientation

class BlindPairs(unittest.TestCase):
    def test_truth(self):
        z=example()
        p=predict(z['scores'],z['route'])
        a=evaluate(p,z['role'],z['route'])
        np.testing.assert_allclose(a['joint'],[1,1/900])
        np.testing.assert_allclose(a['unordered'],[1,2/900])
        np.testing.assert_allclose(a['located'],[1,4/900])
        np.testing.assert_allclose(a['A'],[1,1/36])
        np.testing.assert_allclose(a['B'],[1,1/36])
        np.testing.assert_allclose(a['swapped'],[0,1/900])
    def test_shuffled(self):
        rng=np.random.default_rng(473)
        x=rng.normal(size=(14,2,12))
        u=rng.normal(size=(14,1,12))
        q=np.tile(np.arange(12),(len(x),1))
        p=rng.random((len(x),12)).argsort(1)
        f=predict(x,q)
        np.testing.assert_array_equal(f,predict(x+u,q))
        np.testing.assert_array_equal(orientation(x+u,q),orientation(x,q))
        np.testing.assert_array_equal(orientation(x[:,::-1],q),-orientation(x,q))
        np.testing.assert_array_equal(f,predict(x[:,::-1],q).swapaxes(2,3))
        for subtract in [True,False]:
            np.testing.assert_array_equal(predict(x,q,subtract),predict(
                  np.take_along_axis(x,p[:,None,:],axis=2),p,subtract))
        self.assertFalse(np.allclose(predict(x+u,q,False),predict(x,q,False)))
    def test_bad(self):
        z=example();q=z['route'];x=z['scores']
        with self.assertRaises(ValueError):predict(x,q*0)
        with self.assertRaises(ValueError):predict(x[:,:1],q)
        with self.assertRaises(ValueError):evaluate(predict(x,q),q*0,q)
        with self.assertRaises(ValueError):evaluate(predict(x,q)*.7,z['role'],q)
        with self.assertRaises(ValueError):predict(x,q.astype(float))
    def test_tie(self):
        a=example()
        x=np.ones((2,2,12))
        x[:,0,0]=3
        y=predict(x,a['route'])
        np.testing.assert_allclose(y[:,0,0,1:],.2)
        np.testing.assert_allclose(y[:,0,1:],0)
        np.testing.assert_allclose(y[:,1,1,2],1/30)
if __name__=='__main__':unittest.main()
