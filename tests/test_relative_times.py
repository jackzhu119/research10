"""Clock and independent parsing regressions on fabricated pulses and noise."""
import sys,unittest
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'src'),str(root/'audit')]
from relative_times import solve,decode,offsets,relations
from dual_views import starts,masks
from independent_clock import isolate
from five_codes import pool,votes

class RelativeTimeTests(unittest.TestCase):
    def test_shift_scale(self):
        rng=np.random.default_rng(33)
        t=np.r_[0,rng.integers(15,90,size=11).cumsum()]
        x=rng.normal(size=(t[-1]+105,16))
        a=x[t[:,None]+np.arange(105)]
        for kind in ['raw','sign']:
            p=rng.permutation(12)
            s,G,c,err=decode(a,kind,p,rng)
            self.assertEqual((c,err),(1,0))
            np.testing.assert_array_equal(t,s)
        s,G,c,err=solve(a[:,::-1])
        np.testing.assert_array_equal(s,t[-1]-t)
    def test_disconnected(self):
        rng=np.random.default_rng(817)
        s,G,c,err=solve(rng.normal(size=(12,105,16)))
        self.assertEqual((c,err),(12,0))
        self.assertTrue((s==-1).all())
        G[1,2]=1;G[2,1]=1
        self.assertGreater(offsets(G)[2],0)
    def test_reject(self):
        G=np.zeros((3,3),int)
        G[0,1]=2;G[1,2]=3;G[0,2]=4
        t,_,err=offsets(G)
        self.assertGreater(err,0);self.assertTrue((t<0).all())
        G[0,2]=5
        np.testing.assert_array_equal(offsets(G)[0],[0,2,5])
    def test_sanitized_pulse(self):
        e=np.array([0,20,60,160,0,185,45,45,0,102,102])
        t,w,s,ids=starts(e)
        np.testing.assert_array_equal(t,[1,5])
        np.testing.assert_array_equal(w,[3,3])
        np.testing.assert_array_equal(s,[9])
        np.testing.assert_array_equal(ids,[0,11])
    def test_mapping(self):
        r=np.random.default_rng(105)
        ids=np.stack([np.r_[r.permutation(6),r.permutation(6)+6]for _ in range(5)])
        x=np.isin(ids,[1,9]).astype(float)
        self.assertEqual(np.argmax(votes(pool(x,ids,5))[0]),9)
        self.assertAlmostEqual(votes(np.zeros((1,12)))[0,0],1/36)
    def test_held_labels_cannot_change_clock(self):
        A=np.zeros((12*5*24,22))
        A[:,0]=np.arange(len(A))/512
        for i in range(60):
            t=i*24+np.arange(1,13)
            if i%5==0:A[i*24,20]=1+i//5
            A[i*24,17]=100 if i%5==0 else 0
            A[t,17]=np.r_[20:26,40:46]
            A[t[::6],17]+=40
            A[t,19]=1;A[t[::6],18:20]=[1,0]
            A[t[-1]+2,17]=102;A[t[-1]+2,21]=i%5+1
        d=isolate(A)
        u=np.flatnonzero(A[:,18]==1)
        A[u,17]-=40;A[u+1,17]+=40
        A[u,18:20]=[0,1];A[u+1,18:20]=[1,0]
        z=isolate(A)
        for i in [0,1,2,3,5]:np.testing.assert_array_equal(d[i],z[i])
        self.assertFalse(np.array_equal(d[4],z[4]))
if __name__=='__main__':unittest.main()
