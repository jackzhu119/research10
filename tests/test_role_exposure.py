import unittest
from itertools import product
import numpy as np
from role_exposure import exact,solve,simple,pair_risk,quota


def brute(a,y,q,n):
    rows=len(a)
    p=np.zeros(6);p_any=0
    b=a[:,y]
    for mask in product((False,True),repeat=rows):
        hidden=np.array(mask)
        keep=~hidden
        mass=q**int(hidden.sum())*(1-q)**int(keep.sum())
        ids=[j for j in range(a.shape[1])if np.array_equal(a[keep,j],b[keep])]
        unforced=np.ptp(a[:,ids],axis=1)>0
        lab,c=solve(a,keep,b[keep])
        np.testing.assert_array_equal(c,ids)
        np.testing.assert_array_equal(lab,np.where(unforced,-1,b))
        copy,partial=simple(a,keep,b[keep],n)
        for pred in [copy,partial]:
            assert (pred[pred>=0]==lab[pred>=0]).all()
        p[0]+=mass*unforced.sum()
        if hidden.any():
            p_any+=mass
            p[1]+=mass/len(ids)
            p[2]+=mass*(len(ids)==1)
        p[3]+=mass*(len(ids)-1)
        p[4]+=mass*((copy>=0)&hidden).sum()
        p[5]+=mass*((partial>=0)&hidden).sum()
    p[1:3]/=p_any
    p[[0,4,5]]/=q*rows
    return p


class Role(unittest.TestCase):
    def test_brute(self):
        a=np.array([[1,1,0,0],[0,0,1,1],[1,0,0,1],[0,1,1,0]])
        for m in [a,np.vstack((a,a[:2])),np.vstack((a[:2],a[:2]))]:
            for q in (.2,.71,1.):
                r=exact(m,q);b=pair_risk(m,q)
                for j in range(m.shape[1]):
                    e=brute(m,j,q,2)
                    t=[r[h][j] for h in ('unresolved','key_credit','unique','rivals','same_mask')]
                    np.testing.assert_allclose(t+[quota(q,2)],e,atol=1e-12)
                    self.assertAlmostEqual(t[3],b['rivals'][j])
                    self.assertLessEqual(t[0],b['unresolved_upper'][j]+1e-12)

    def test_repeat(self):
        a=np.arange(36)
        m=np.vstack([a[None]//6==np.arange(6)[:,None],a[None]%6==np.arange(6)[:,None]])
        q=.2
        r=exact(np.tile(m,(15,1)),q)
        np.testing.assert_allclose(r['rivals'],10*q**30+25*q**60,rtol=1.e-11,atol=1.e-300)
        self.assertTrue(np.all(r['key_error']>0))

    def test_fail_closed(self):
        m=np.eye(4,dtype='i1')
        v=np.array([1,0,1,0],bool)
        z,c=solve(m,v,[1,1])
        self.assertEqual(len(c),0)
        self.assertTrue((z==-1).all())
        with self.assertRaises(ValueError):solve(m,v,[1,1,0,0])
        with self.assertRaises(ValueError):solve(m,v,[1,-1])
        with self.assertRaises(ValueError):exact(m,0.)
        with self.assertRaises(ValueError):exact(np.eye(21))

    def test_alias(self):
        a=np.array([[1,1,0],[0,0,1]])
        r=exact(a,q=1)
        np.testing.assert_allclose(r['ideal'],[.5,.5,1])
        np.testing.assert_allclose(r['key_credit'],1/3)
        np.testing.assert_allclose(r['forced'],0)

if __name__=='__main__':unittest.main()
