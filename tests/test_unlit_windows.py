import unittest
import numpy as np
from unlit_windows import eligibility,from_samples,paired,train_rows,I,J


class Shield(unittest.TestCase):
    def test_endpoints(self):
        for fs in (1000,256):
            w=(fs+3)//4;d=(3*fs+4)//5
            t=np.array([[1000,1000-w,1001-w,999+d,1000+d]])
            a=np.zeros((1,5,36),int)
            a[0,0,0]=1
            _,no=eligibility(a,t,fs)
            self.assertEqual(no[0,:,0].tolist(),[False,True,False,False,True])

    def test_external(self):
        a=np.zeros((2,2,36),bool)
        t=np.array([[100,2000],[101,3100]])
        u,v=eligibility(a,t,1000)
        self.assertFalse(v[:,0].any())
        self.assertTrue(v[:,1].all())

    def test_raw(self):
        r=np.random.default_rng(601)
        t=np.array([[800,1400,2000,2970,3400]])
        x=r.normal(size=(4000,5))
        a=np.zeros((1,5,36),int)
        a[0,0,0]=1;a[0,1,1]=1
        yes,no=eligibility(a,t,1000)
        raw=from_samples(x,t,1000)
        u,y,k=train_rows(raw,yes,no,np.array([0]))
        x[800:1400]+=r.normal(size=(600,5))*1.e5
        v=from_samples(x,t,1000)
        np.testing.assert_array_equal(u,v[k])
        self.assertFalse(k[0,0])

    def test_symmetry(self):
        r=np.random.default_rng(602)
        a=r.random((1,85,36))<.09
        t=np.arange(85)[None]*1000
        y,n=eligibility(a,t,1000)
        x=r.normal(size=(1,85,8));w=r.normal(size=8)
        _,v,num=paired(x,w,y,n)
        index=np.flatnonzero((I==0)&(J==35)).item()
        i,j=I[index],J[index]
        self.assertTrue(num[0,index].min()>0)
        b=x.copy();b[0,a[0,:,i]|a[0,:,j]]+=1.e4
        _,q,_=paired(b,w,y,n)
        self.assertEqual(v[0,index],q[0,index])
