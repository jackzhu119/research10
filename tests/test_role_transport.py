import unittest
from itertools import permutations,product
import numpy as np
from role_transport import effects,replay,estimate,role_tables,FIELDS,credit


class Stub:
    """Exhaust independent slot and score permutations for tiny fixtures."""
    def __init__(self,combinations):
        self.seq=iter(np.asarray(combinations).T)
    def permuted(self,a,axis):
        values=list(permutations(a[0]))
        return np.asarray([values[i]for i in next(self.seq)])


class RoleTransportTest(unittest.TestCase):
    def setUp(self):
        self.a=([3.,1.,-2.],[[1,1,0],[0,1,0],[0,0,1]],0)
        self.b=([1.,4.,2.],[[0,0,1],[0,1,1],[1,0,0]],2)

    def test_exact_small(self):
        data,pos,n=role_tables(self.a,self.b)
        # Each arm has exactly one role of length two.
        cases=list(product(range(2),range(1),range(1),range(2),range(2),range(1),range(1),range(2)))
        a,b=replay(data,pos,n,Stub(cases),len(cases),True)
        for i,v in enumerate((a,b)):
            _,d,y=data[i]
            self.assertEqual(sum(v[1].ravel()),len(cases)*2)
            for r,k in enumerate(v[2:]):
                for j in range(len(cases)):
                    t=v[1][j]
                    u=np.sum(k[j,t,None]*d[t],axis=0)
                    self.assertAlmostEqual(credit(k[j],d,y),float(u[y]==max(u))/sum(u==max(u)))
                    other=(b,a)[i]
                    p=v[1][j];h=other[1][j]
                    g,o=data[1-i][1:]
                    for w in (0,1):
                        np.testing.assert_array_equal(k[j][p&(d[:,y]==w)],other[2+r][j][h&(g[:,o]==w)])
        self.assertEqual(len(set(a[2][:,0])),1)

    def test_identity(self):
        a,n=estimate(self.a,self.b,seed=3,batches=4,draws=31)
        np.testing.assert_array_equal(n,[1,1])
        np.testing.assert_allclose(a[:,1:5].sum(1),a[:,0])
        np.testing.assert_allclose(a[:,2:4].sum(1),a[:,5])
        z,_=estimate(self.a,self.a)
        np.testing.assert_array_equal(z[:,[0,2]],np.zeros((16,2)))
        q=effects(.5,1.,.25,.8,.5,.25,.35,.7)
        self.assertAlmostEqual(q['design']+q['placement']+q['source'],.5)

    def test_shape(self):
        with self.assertRaises(ValueError):estimate(self.a,([1],[[]],0))
        with self.assertRaises(ValueError):estimate(self.a,self.b,draws=0)
        with self.assertRaises(ValueError):estimate(self.a,([1,2],[[0,1],[1,0]],0))
        with self.assertRaises(ValueError):estimate(self.a,([1,2,3],[[1,0,0]]*3,0))
