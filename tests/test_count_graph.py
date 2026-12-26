import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from count_graph import *
from collections import Counter

class CountGraph(unittest.TestCase):
    def test_little(self):
        for K in (2,3,4):
            for r in (1,2):
                ans,dist=graph_law(K,r)
                self.assertAlmostEqual(ans['marginal'],ans['tie'])
                self.assertAlmostEqual(ans['unique'],dist[1])
                if K==2:
                    self.assertAlmostEqual(ans['bits'],0)
                    self.assertAlmostEqual(ans['marginal'],.5)
    def test_exact_row(self):
        for K,r in [(3,2),(4,1),(5,2)]:
            q=K-1
            d=Counter(tuple(word.count(c)==r for c in range(q))for word in product(range(q),repeat=q*r))
            mass=row_pmf(K,r)
            for mask in product((0,1),repeat=q):
                self.assertEqual(F(d[mask],q**(q*r)),mass[sum(mask)])
    def test_prefix(self):
        K=3;r=2
        rows=np.array(list(product(range(K),repeat=K*r)))
        p=np.array(list(permutations(range(K))))
        for t in range(7):
            for v in product(range(K),repeat=t):
                hit=(rows[:,:t]==v).all(1)
                q=np.array([np.sum(hit&((rows==c).sum(1)==r))for c in range(K)])
                n=prefix_weight(K,r,np.bincount(v,minlength=K))
                if q.sum():np.testing.assert_allclose((n/n.sum()).astype(float),q/q.sum())
                else:self.assertFalse(n.any())
    def test_true_joint(self):
        p=np.array(list(permutations(range(3))))
        # All row counts include exactly one occurrence of the designated
        # 1, 2, 0 respectively. The remaining row choices form no cycle.
        z=np.array([1,0,0,2,0,0,0,1,1])
        a=posterior(z,3,1,p)
        np.testing.assert_array_equal(p[a>0],[[1,2,0]])
if __name__=='__main__':unittest.main()
