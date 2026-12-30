import itertools,unittest
import numpy as np
from position_plan import check_plan,counts,minimum,assign
from counter_schedule import evaluate


class TestPosition(unittest.TestCase):
    def setUp(self):
        self.case=np.array([[0,2],[1,2],[1,3],[1,2]])
        self.trade=np.array([[0,0],[3,3],[0,3],[0,3],[4,2],[4,4],[4,3],[1,0],[1,2]])

    def exhaustive(self,x):
        all_rows=[set(itertools.permutations(row))for row in x]
        best=[x.size]*2
        for z in itertools.product(*all_rows):
            by_label=np.array([[(np.array(col)==k).sum()for col in zip(*z)]for k in np.unique(x)])
            b=int(by_label.max(0).sum())
            best[0]=min(best[0],b)
            if np.ptp(by_label,axis=1).max()<=1:best[1]=min(best[1],b)
        return best

    def test_tied_information_differs(self):
        x=self.case
        other=np.array([[0,2],[1,2],[1,3],[2,1]])
        self.assertEqual(evaluate(x,other)['balanced']['max_range'],1)
        self.assertEqual(counts(other),4)
        self.assertEqual(self.exhaustive(x),[3,3])
        with self.assertRaises(ValueError):check_plan(x,other)
        for seed in range(4):
            y=assign(x,seed)
            self.assertEqual(counts(y),3)
            self.assertEqual(check_plan(x,y)['balanced_hits'],3)

    def test_different_bounds(self):
        x=self.trade
        self.assertEqual(self.exhaustive(x),[5,6])
        self.assertEqual(minimum(x),dict(global_hits=5,balanced_hits=6,items=18))
        self.assertEqual(counts(assign(x,651)),6)
        other=assign(x,651,balanced=False)
        self.assertEqual(counts(other),5)
        with self.assertRaises(ValueError):check_plan(x,other)

    def test_exact_and_seed(self):
        rng=np.random.default_rng(651)
        for n,m,k in [(3,3,4),(5,2,5),(4,3,6),(3,4,5),(4,2,9)]:
            x=rng.integers(k,size=(n,m))
            best=self.exhaustive(x)
            y=assign(x,123)
            np.testing.assert_array_equal(y,assign(x,123))
            rep=check_plan(x,y)
            self.assertEqual(best,[rep['global_hits'],rep['balanced_hits']])
            self.assertEqual(counts(assign(x,986,balanced=False)),best[0])

    def test_words_relabel(self):
        x=self.trade
        labels=np.array([list(t)for t in ['甲乙','乙丙','丁戊','己甲','戊乙']])
        w=labels[x]
        y=assign(w,4)
        r=check_plan(w,y)
        self.assertEqual((r['global_hits'],r['balanced_hits']),(5,6))
        self.assertEqual(y.shape,w.shape)
        both=minimum(x[::-1,::-1])
        self.assertEqual(minimum(w),both)

    def test_invalid(self):
        for x in [np.array([[1,2]]),np.zeros((2,4),float),np.array([[''],['A']]),np.ones((3,1,0),int)]:
            with self.assertRaises(ValueError):assign(x)
        x=self.case.copy()
        with self.assertRaises(ValueError):check_plan(x,x[:2])
        y=assign(x,5);y[0,1]=99
        with self.assertRaises(ValueError):check_plan(x,y)

    def test_limits(self):
        for a in [np.arange(12).reshape(3,4),np.array([[1],[1],[2]]),np.ones((7,8),int),
                  np.repeat(np.arange(4)[:,None],4,axis=1)]:
            z=assign(a,651)
            self.assertEqual(counts(z),max(a.shape[1],np.bincount(a.ravel()).max()))
            np.testing.assert_array_equal(np.sort(z,axis=1),np.sort(a,axis=1))
