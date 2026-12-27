import unittest
import numpy as np
from arabic_prompts import recover,KEYS,BOARD,bipartitions


class Keyboard(unittest.TestCase):
    def test_layout(self):
        self.assertEqual(len(KEYS),30)
        self.assertEqual(KEYS['أ'],(5,6))
        self.assertEqual(KEYS['ج'],(1,6))
        self.assertEqual(KEYS['ط'],(5,9))
        self.assertEqual(KEYS['ي'],(3,11))

    def test_unique_partition(self):
        self.assertEqual(bipartitions(KEYS.values()),[(1,2,3,4,5)])
        self.assertGreater(len(bipartitions([(1,6)])),1)

    def test_binary_repeats(self):
        rng=np.random.default_rng(21)
        z=np.array([rng.permutation(11)+1 for _ in range(45)]).reshape(3,165)
        letters=['ك','ل','ش']
        target=np.array([KEYS[a]for a in letters])
        b=(z[:,:,None]==target[:,None,:]).any(2).astype(int)
        np.testing.assert_equal(recover(z,b),target)
        u=z.copy()
        a=np.where(b[0,:11])[0][0];c=np.where(1-b[0,:11])[0][0]
        u[0,a],u[0,c]=u[0,c],u[0,a]
        with self.assertRaises(ValueError):recover(u,b)
        with self.assertRaises(ValueError):recover(z,1-b)
        with self.assertRaises(ValueError):recover(z[:,:-1],b[:,:-1])


if __name__=='__main__':unittest.main()
