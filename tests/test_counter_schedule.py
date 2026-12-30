from collections import Counter
from pathlib import Path
import itertools,sys,unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from counter_schedule import plan,observed,references,evaluate,within_index


class CounterScheduleTest(unittest.TestCase):
    def test_irregular_rows_and_repeats(self):
        for n,L,k in [(2,1,1),(3,2,5),(5,7,3),(12,3,23),(14,4,2),(54,28,36),(31,9,1)]:
            a=np.random.default_rng(409).integers(k,size=(n,L))
            b=plan(a,403)
            self.assertTrue(np.array_equal(b,plan(a,403)))
            np.testing.assert_array_equal(np.sort(b),np.sort(a))
            z=evaluate(a,b)
            self.assertLessEqual(z['balanced']['max_range'],1)
            self.assertLessEqual(z['balanced']['information'],z['original']['information']+1.e-10)
            self.assertLessEqual(z['balanced']['oracle'],z['reference']['balanced_lookup_upper']+1.e-10)

    def test_small_exact(self):
        a=np.array([[0,0,1],[1,2,0],[2,2,1]])
        pools=[list(set(itertools.permutations(row)))for row in a]
        all_scores=[observed(np.array(u))for u in itertools.product(*pools)]
        t=references(a)
        self.assertEqual(min(u['collisions']for u in all_scores),t['min_collisions'])
        self.assertAlmostEqual(min(u['information']for u in all_scores),t['min_information'])
        avg=np.mean([u['information']for u in all_scores])
        self.assertAlmostEqual(avg,t['independent_information'])
        origins=[np.stack([np.roll(x,i)for x,i in zip(a,j)])for j in itertools.product(range(3),repeat=3)]
        self.assertAlmostEqual(np.mean([observed(o)['support']for o in origins]),t['independent_support'])
        self.assertAlmostEqual(np.mean([observed(o)['information']for o in origins]),avg)

    def test_whole_words(self):
        x=np.array([[list('AB'),list('AC')]]*6)
        y=plan(x,2)
        for a,b in zip(x,y):
            self.assertEqual(Counter(map(tuple,a)),Counter(map(tuple,b)))
        z=evaluate(x,y)
        self.assertEqual(z['balanced']['information'],0.)
        self.assertGreater(z['character_after']['information'],0.)
        self.assertAlmostEqual(z['character_after']['information'],within_index(x))
        self.assertEqual(z['balanced']['oracle'],.5)

    def test_validation(self):
        for u in [np.zeros((3,2)),np.zeros((3,0),int),np.zeros((1,3),int),[1,2],[[1],[None]],[['AA'],['']]]:
            with self.assertRaises(ValueError):plan(u,1)
        with self.assertRaises(ValueError):evaluate([[1,2],[1,2]],[[1,1],[2,2]])
        with self.assertRaises(ValueError):evaluate([[1,2],[1,2]],[[1,2]])
        with self.assertRaises(ValueError):within_index([[0,1],[0,1]])
