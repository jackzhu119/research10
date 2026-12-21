import unittest
import numpy as np
from address_proof import check,exhaustive,grouped,queues
from native_signal import Axes
class Proof(unittest.TestCase):
    def test_exhaustive(self):
        for m in range(2,11):self.assertEqual(grouped(m),exhaustive(m))
        self.assertEqual(check(10,1,1,10),(True,False,False))
        self.assertFalse(any(check(2,2,1,1)))
        self.assertEqual(check(10,0,0,1),(True,True,True))
    def test_routing(self):
        rng=np.random.default_rng(117)
        for route in ('HV','HH'):
            x=rng.normal(size=(29,2))
            images=[]
            for k in [1,2,3,4]:
                a=Axes(route=route,length=15)
                for j in range(4):a.consume(j+1,x[j*5:j*5+5])
                a.consume(k,x[20:])
                y=a.affine()
                for j,c in enumerate(route):
                    z=np.r_[x[:10,j] if c=='H' else x[10:20,j],x[20:,j]]
                    num,den=queues(15,5,5,9,k-1 if c=='H' and k<3 else k-3 if c=='V' and k>2 else 2)
                    mu=np.dot(z,num)/den
                    sd=np.sqrt(np.dot(z*z,num)/den-mu**2)
                    np.testing.assert_allclose([mu,sd],y[j])
                images.append(tuple((x[0]-y[:,0])/y[:,1]))
            self.assertEqual(len(set(images)),3 if route=='HH' else 4)
    def test_rounded_collision(self):
        # A large equal history and a small write remain distinct but fit one display cell.
        v=[]
        for k in [1,2]:
            a=Axes(route='H',length=750)
            a.consume(1,np.tile([[-1.],[1.]],(200,1)))
            a.consume(2,np.tile([[-1.],[1.]],(210,1)))
            a.consume(k,np.array([[.05],[-.05]]))
            mu,sd=a.affine()[0];v.append(2047.5-54.6*mu/sd)
        self.assertNotEqual(*v)
        self.assertEqual(*np.floor(v))
