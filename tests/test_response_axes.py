import unittest,sys
from pathlib import Path
base=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(base/'src'),str(base/'audit')]
from response_pairs import *
from response_moment import fit,leading
from response_test import profile
from single_display import design,kernels,segment
from oddball_windows import bins
from oddball_design import VIS
from hidden_moment import certificate
class TestResponse(unittest.TestCase):
    def test_ambiguity(self):
        rng=np.random.default_rng(194)
        B=rng.normal(size=(12,7))
        h=np.array([.4,-1.3,3.])
        X=(B[:,2]-B[:,5])[:,None]*h
        for i,j,x in [(2,5,X),(5,2,-X)]:
            r=profile(B,x,h,i,j,False)
            self.assertEqual(r['directed'],1)
            self.assertEqual(r['opposite'],0)
            self.assertEqual(r['unordered'],1)
            r=profile(B,x,-h,i,j,False)
            self.assertEqual(r['directed'],0)
            self.assertEqual(r['unordered'],1)
        self.assertEqual(profile(B[:,:2]*0,X,h,0,1,True)['directed'],.5)
    def test_unlabeled(self):
        rng=np.random.default_rng(25688)
        b=np.array([1,1,0,-1,0,-1.])[:,None]
        g=np.ones(6);M=np.eye(6)-1/6
        A=certificate(b.T,g).kernel
        keys=Display(np.hstack([b,-b]),g,M,{k:A for k in METHODS})
        h=np.array([1.,2.,-5.,-2.])
        units=[]
        for _ in range(90):
            x=b*h*rng.choice([-1.,1.])+.2*rng.normal(size=(6,4))
            units.append(Pair('p',x,np.zeros_like(x)))
        C,_,q=fit(units,{'p':keys},h)
        a=C@q['full'].vector
        self.assertGreater(h@a/(np.linalg.norm(h)*np.linalg.norm(a)),.99)
        C2,_,w=fit([Pair(u.display,u.z,u.x)for u in units],{'p':keys},h)
        np.testing.assert_allclose(C,C2)
        np.testing.assert_allclose(w['full'].vector,q['full'].vector)
    def test_extract(self):
        x=np.arange(4000.)[:,None];t=np.array([2000])
        a,v=bins(x,t,1000)
        self.assertTrue(v.all())
        np.testing.assert_allclose(a[0,:,0],np.arange(7)*100+150)
        q=np.random.default_rng(4).normal(size=(6,7,26))
        np.testing.assert_allclose(car(q,SCALP),car(q[...,::-1],SCALP[::-1]))
        self.assertEqual(len(SCALP),26)
    def test_blocks(self):
        letters=np.tile(np.repeat(np.arange(5),8),(4,1))
        rng=np.random.default_rng(52)
        for row in letters:rng.shuffle(row)
        W,B,M,U=design(letters)
        self.assertEqual(B.shape,(160,120))
        np.testing.assert_allclose(np.eye(5)[letters.ravel()].T@U,0,atol=1.e-11)
        np.testing.assert_allclose(U.reshape(4,40,-1).sum(1),0,atol=1.e-11)
        x=np.r_[np.tile(np.arange(5),2),letters.ravel(),1,2]
        t=np.arange(len(x))+np.repeat([0,20,40,60,80,100],[10,40,40,40,40,2])
        idx,standard,unambiguous=segment(VIS,x,t)
        self.assertFalse(standard);self.assertTrue(unambiguous)
        np.testing.assert_array_equal(x[idx],letters)
    def test_kernel_basis(self):
        rng=np.random.default_rng(20)
        for g in [np.ones(17),np.arange(17)%2]:
            v=rng.normal(size=(17,4));a=certificate(v.T,g)
            H=np.eye(len(np.unique(g)))[np.unique(g,return_inverse=True)[1]]
            M=np.eye(len(g))-H@np.linalg.pinv(H)
            c=kernels(M,M@v)[0]
            np.testing.assert_allclose(c.kernel,a.kernel,atol=1.e-9)
if __name__=='__main__':unittest.main()
