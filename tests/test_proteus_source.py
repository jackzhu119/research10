import unittest
from itertools import permutations
from collections import Counter
import numpy as np
from proteus_source import fit,counts,uniform

class ScheduleCounts(unittest.TestCase):
    def test_law(self):
        ways=Counter()
        for v in set(permutations([0,1,2]*2)):
            c=counts(v)
            ways[int((c*c).sum())]+=1
        self.assertEqual(ways,uniform(2))
    def test_fit(self):
        np.testing.assert_array_equal(fit(counts([1,0,2]*6)),[1,0,2])
