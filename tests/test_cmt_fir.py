import numpy as np,unittest
from cmt_fir import kernel,analytic,spatial,L,R,F,O,GRID
class Envelope(unittest.TestCase):
    def test_convolution(self):
        a=np.random.default_rng(123).normal(size=(2,5617))
        for name,x in zip(['beta','high'],analytic(a)):
            self.assertEqual(x.shape,(2,len(GRID)))
            for j,q in enumerate(a):
                np.testing.assert_allclose(x[j],np.convolve(q,kernel(name),mode='valid')[::5],atol=2e-13)
    def test_wave(self):
        t=np.arange(5617)*.001
        y=np.array([np.cos(2*np.pi*f*t)for f in [4,20,70,120]])
        b,h=list(analytic(y))
        for q,k in zip([b,h],[1,2]):
            self.assertLess(np.max(abs(abs(q[k])-1)),.01)
            self.assertLess(np.max(abs(np.delete(q,k,0))),.005)
    def test_maps(self):
        f=L+R+F+O+['F7','F8','C5','C6']+[str(k)for k in range(40)]+['EMG1','EMG2']
        m,i,n=spatial(f)
        np.testing.assert_allclose(np.add.reduceat(m.sum(1),i),[0,0,5,5,0,0,0,0,0,1,1])
        self.assertEqual(m.shape[0],n.sum())
