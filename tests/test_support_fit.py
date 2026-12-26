import sys,unittest
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/k)for k in ['src','audit']]
from support_fit import *
class TestSupportFit(unittest.TestCase):
    def test_oas(self):
        X=np.random.default_rng(13).normal(size=(1320,20))
        C=oas(X,assume_centered=True)[0]
        np.testing.assert_allclose(C,oracle(X.T@X/len(X),len(X)),atol=1.e-13)
    def test_invariant(self):
        rng=np.random.default_rng(402)
        n,k,r,p=22,6,10,9
        t=np.arange(n)[:,None,None]*24000+np.arange(k)[None,:,None]*250+np.arange(r)[None,None,:]*2000
        h=rng.normal(size=p);h/=np.linalg.norm(h)
        x=[];y=[]
        for _ in range(7):
            labels=rng.integers(0,k,size=n)
            s=np.eye(k)[labels][...,None,None]*h+.1*rng.normal(size=(n,k,r,p))
            v=s+rng.normal(size=(n,1,r,p))+rng.normal(size=(1,k,r,p))
            u,j=rng.permutation(n),rng.permutation(k)
            x.append(prepare(Panel((s,),(),(t,))))
            y.append(prepare(Panel((v[u][:,j],),(),(t[u][:,j],))))
        a=learn(x)[0];b=learn(y)[0]
        self.assertGreater(a['cross']@h,0)
        for name in a:np.testing.assert_allclose(a[name],b[name],rtol=1.e-8,atol=1.e-10)
        q=cubic(x[1],h);np.testing.assert_allclose(q,-cubic(x[1],-h))
if __name__=='__main__':unittest.main()
