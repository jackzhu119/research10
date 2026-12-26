from pathlib import Path
import sys,unittest
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/k)for k in ('src','audit')]
from tu_blind import *
from support_fit import Panel,prepare,learn
from support_likelihood import train_models
class CrossGroupTests(unittest.TestCase):
    def test_equal_design(self):
        # Equal complete data reduce to the existing panel estimator.
        rng=np.random.default_rng(11)
        n,k,r,f=11,6,10,8;h=rng.normal(size=f)
        T=np.arange(n*r*k).reshape(n,r,k).transpose(0,2,1)*64
        T=T+np.arange(n)[:,None,None]*2500
        L=[];D=[]
        for _ in range(6):
            y=np.eye(k)[rng.integers(0,k,size=n)][:,:,None,None]*h
            x=y+.5*rng.normal(size=(n,k,r,f))
            u=Panel((x,),tuple(range(n)),(T,))
            L.append(prepare(u));D.append(block(u,217,256))
        w,C,v,_=crossfit(D)
        a=learn(L)[0]
        for name in w:np.testing.assert_allclose(a[name],w[name],atol=1.e-10)
        data=np.stack([z.x[:,:,z.live].sum(2)for z in D])
        g,_=train_models(data,C,v,8)
        for key,profile in [('em_center',False),('em_profile',True)]:
            b,details=latent(D,C,v,profile)
            np.testing.assert_allclose(g[key],b,atol=1.e-7)
            self.assertGreater(h@b,0)
if __name__=='__main__':unittest.main()
