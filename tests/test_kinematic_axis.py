import unittest
from kinematic_axis import all_changes,np
from kinematic_sample import strokes
class Supplement(unittest.TestCase):
    def test_excursion(self):
        v=np.array([0,1,175,175,50,5,5,30,175,175,2,0,0])
        x=np.stack([v,np.zeros_like(v)],axis=1)
        a,b=all_changes(x)
        np.testing.assert_array_equal(a,[1,4,10]);np.testing.assert_array_equal(b,[2,8,11])
        l,r,checks=strokes(x)
        np.testing.assert_array_equal(l,a[[0,2]]);np.testing.assert_array_equal(r,b[[0,2]])
        self.assertEqual(checks['zero_moves'],1)
