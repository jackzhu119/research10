import unittest
import numpy as np
from prompt_paths import infer,tracks,resolve

class PromptTransitions(unittest.TestCase):
    def test_overlap(self):
        r=np.repeat([1,2,3],25)
        y=np.tile([1,2,2,1],19)[:75]
        path,s,ok,errors,closed=infer(y,r,2)
        self.assertTrue(ok[-1,0])
        self.assertEqual(s[-1,1],-1)
        self.assertEqual(s[-1,0],0)
        self.assertEqual(path[-1],0)
        self.assertEqual(errors[:,0].sum(),0)
        self.assertEqual(errors[:,3].sum(),12)
        self.assertEqual(closed[:,0].sum(),37)
    def test_no_solution(self):
        a=infer([1,1],[1,1],2)
        np.testing.assert_equal(a[1][-1],[-2,-2])
        self.assertTrue(infer([1,1],[1,1],2,1)[2].all())
    def test_causal(self):
        rng=np.random.default_rng(123)
        r=np.repeat([1,2,3],25)
        for w in [2,4]:
            z=np.concatenate([rng.permutation(w)+1 for _ in range(40)])[:75]
            out=infer(z,r,w)
            for k in [2,24,25,26,51,68]:
                x=infer(z[:k],r[:k],w)
                for i,j in zip(out,x,strict=True):np.testing.assert_array_equal(i[:k],j)
    def test_binary_resets(self):
        y=np.tile([1,2,2,1],7)[:25]
        path,s,ok,*_=infer(np.tile(y,3),np.repeat([1,2,3],25),2)
        self.assertFalse(ok[-1,0])
        self.assertEqual(path[-1],3)
        np.testing.assert_equal(s[-1],[1,1])
