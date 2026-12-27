import unittest
import numpy as np
from swap_training import matching
from pair_exclusion import overlap
from verify_native_bias import pairs
from verify_swap_training import score


class TrainingSwap(unittest.TestCase):
    def test_matching(self):
        n=96
        e=overlap(np.arange(n),3)
        edges=np.column_stack(np.nonzero(np.triu(e,1)))
        ids=np.tile(np.arange(12),8)
        g=np.random.default_rng(9000)
        for p in [.1,.25,.5,0.,1.]:
            q=g.random(n)<p
            a,b=matching(ids,q,edges,314)
            np.testing.assert_array_equal(a,~q&~(e@q))
            self.assertFalse((b&q).any())
            for i in range(12):
                m=(ids==i)&~q
                self.assertEqual(a[m].sum(),b[m].sum())
                self.assertEqual(b[m&~a].sum(),min(a[m].sum(),(~a[m]).sum()))

    def test_aucs(self):
        rng=np.random.default_rng(102)
        p=rng.integers(5,size=250)
        y=rng.random(len(p))<.2
        g=np.repeat(np.arange(5),50)
        x=rng.integers(3,size=(4,len(y),3))
        auc,n=score(y,p,g,x)
        for h,data in enumerate(x):
            q,b=pairs(y,p,g,data)
            np.testing.assert_allclose(auc[h],q[1],atol=1.e-14)
            self.assertEqual(n,b[1])
