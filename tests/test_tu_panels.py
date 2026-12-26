from pathlib import Path
import sys,unittest
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/t)for t in ['src','audit']]
from tu_panels import *
class TUPhysical(unittest.TestCase):
    def test_alignment(self):
        rng=np.random.default_rng(633)
        K=6;T=12;R=10
        stim=np.concatenate([rng.permutation(K)for _ in range(T*R)])
        ids=np.repeat(np.arange(T),K*R)
        t=np.arange(len(stim))*40
        t[40]=t[39]
        ok=np.ones(len(t),bool);ok[-1]=False
        a=align(ids,stim,t,ok,K)
        self.assertEqual([r for r,v,g in a if not g],[0,T-1])
        for r,v,g in a:
            for k,h in enumerate(v):self.assertTrue((stim[h]==k).all())
    def test_gap(self):
        x=np.arange(8*10*6).reshape(8,10,6).transpose(0,2,1)*40
        x+=np.arange(8)[:,None,None]*500
        v,p,q,d=safe_indices(x,213)
        self.assertTrue(len(q));self.assertGreaterEqual(d,213)
        for idx in q:
            for i,j in combinations([0]+list(idx),2):
                self.assertGreaterEqual(np.min(abs(x[:,:,i].ravel()[:,None]-x[:,:,j].ravel())),213)
        with self.assertRaises(ValueError):safe_indices(x*0,213)
if __name__=='__main__':unittest.main()
