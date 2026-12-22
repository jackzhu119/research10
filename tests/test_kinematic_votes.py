from kinematic_votes import *
import unittest
class Sensor(unittest.TestCase):
    def test_half_seconds(self):
        x=np.zeros((2,90,71))
        x[:,10:20,64]=1.;x[:,20:60,64]=np.repeat([2,1,4,5],10)
        q,d=windows(x,'hand')
        np.testing.assert_array_equal(q[0],[1,0,3,4,1,3,1])
        np.testing.assert_array_equal(d[1],[1,0,0,0,3,0,4,0])
        x[:,:10]=np.nan;x[:,60:]=np.nan;x[:,:,69:]=np.nan
        np.testing.assert_array_equal(windows(x,'hand')[1],d)
        np.testing.assert_array_equal(windows(x,'scalp')[0],np.zeros((2,7)))
    def test_recovery(self):
        r=np.random.default_rng(274)
        y=np.arange(240)%4
        x=np.eye(4)[y]+.05*r.normal(size=(len(y),4))
        v,t,g,c=calibrate(x,y,np.arange(240)//48,x)
        np.testing.assert_array_equal(t,y);np.testing.assert_array_equal(g,y)
        np.testing.assert_array_equal(c,60*np.eye(4))
        np.testing.assert_allclose(v,(c+.5)/62)
        x1=x.copy();x1[40:]*=-20
        w,h,z,k=calibrate(x,y,np.arange(240)//48,x1)
        np.testing.assert_array_equal(w,v);np.testing.assert_array_equal(g,z)
        np.testing.assert_array_equal(t[:40],h[:40])
