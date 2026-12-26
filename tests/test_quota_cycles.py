import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from quota_cycles import *
from itertools import product
class TestDAG(unittest.TestCase):
    def test_exact(self):
        for k,r in [(2,2),(3,5),(4,2),(4,8)]:
            b=[exclude(k,r,s)for s in range(k)]
            u,v=finite(b)
            x,l=graph_law(k,r)
            self.assertEqual(u,analytic(k,r)[1])
            self.assertAlmostEqual(float(v),x['forced'])
            np.testing.assert_allclose(parameter(k,r),[x['p'],x['unique'],x['forced']],atol=1.e-11)
    def test_bits(self):
        from itertools import permutations
        k=4
        x=np.array(list(product([False,True],repeat=12))).reshape(-1,k,k-1)
        edges=np.zeros((len(x),k,k),bool)
        edges[:,~np.eye(k,dtype=bool)]=x.reshape(len(x),-1)
        edges|=np.eye(k,dtype=bool)
        same=np.ones((len(x),k),bool)
        for p in permutations(range(k)):
            valid=edges[:,np.arange(k),p].all(1)
            same[valid]&=np.arange(k)==p
        np.testing.assert_array_equal(same,transitive(x))
    def test_balanced(self):
        for k in range(2,10):self.assertEqual(finite([F(1)]+[F(0)]*(k-1)),(0,0))
        self.assertEqual(finite([F(1)]*8),(1,8))
if __name__=='__main__':unittest.main()
