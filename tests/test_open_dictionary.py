import itertools,unittest
import numpy as np
from open_dictionary import match_labels,quota,size
class Library(unittest.TestCase):
    def test_all_paths(self):
        strings=np.array(sorted(set(itertools.permutations([0,0,1,1,2,2]))))
        donors=strings[[0,1,1,3,5]]
        self.assertEqual(len(strings),size(3,2))
        seen={};total=0.
        for v in strings:
            p,c,m,n,e=match_labels(v,donors,3,2)
            self.assertLess(abs(e),1e-10)
            for j in range(len(v)):
                a=tuple(v[:j])
                if a in seen:np.testing.assert_array_equal(p[j],seen[a])
                seen[a]=p[j]
            w=p[np.arange(len(v)),v].prod()
            self.assertAlmostEqual(w,.5/len(strings)+.5*np.mean((donors==v).all(1)))
            self.assertGreaterEqual(w+1.e-12,.5/len(strings))
            total+=w
        self.assertAlmostEqual(total,1.)
    def test_invalid(self):
        with self.assertRaises(ValueError):match_labels(np.array([0,1]),np.array([[0,0]]),2,1)
