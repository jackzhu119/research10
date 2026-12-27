import unittest
import numpy as np
from keyboard_readout import coordinates,panel_score,prior


class KeyboardReadout(unittest.TestCase):
    def test_schedule_independence(self):
        rng=np.random.default_rng(7)
        O=np.stack([rng.permutation(np.arange(1,12))for j in range(210)]).reshape(14,165)
        score=np.isin(O,[2,11]).astype(float)
        ok=np.ones(O.shape,bool)
        ok[0,0]=False
        z=panel_score(O,ok.ravel(),score[ok])
        self.assertEqual(coordinates(np.array([[2,11]]))[0],26)
        np.testing.assert_equal(z.argmax(1),np.full(14,26))
        # Any stimulus permutation with the EEG-to-identity link intact.
        perm=rng.permutation(165)
        v=panel_score(O[:,perm],ok[:,perm].ravel(),score[:,perm][ok[:,perm]])
        np.testing.assert_array_equal(v,z)
        with self.assertRaises(ValueError):coordinates(np.array([[6,7]]))

    def test_unequal_frequencies(self):
        scores=np.eye(30)[:4,::-1]
        y=np.array([[3,1,3,1],[3,1,3,1]])
        z=prior(scores,y)
        np.testing.assert_equal(z['position'].argmax(1),y[0])
        self.assertEqual(z['pool_frequency'][0,1],.5)
        np.testing.assert_equal(z['pool_mode'],z['pool_frequency'])
        np.testing.assert_equal(z['joint_set'],z['pool_frequency'])
        np.testing.assert_equal(z['wave'].argmax(1),[29,28,27,26])

if __name__=='__main__':unittest.main()
