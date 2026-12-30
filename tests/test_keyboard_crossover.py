import unittest,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'audit'))
from keyboard_crossover import fit


class Matched(unittest.TestCase):
    def test_training_invariance(self):
        rng=np.random.default_rng(639)
        n,w,d=8,18,11
        x=rng.normal(size=(n,w,d))
        folds=rng.permutation(n*w).reshape(n,w)%5
        truth=rng.permuted(np.tile(np.arange(w),(n,1)),axis=1)<3
        q=3;donor=4
        cal=rng.normal(size=(150,d)),rng.random(150)<.2
        for f in range(5):
            allowed=np.arange(n*w).reshape(n,w)
            test=allowed[q,folds[q]==f]
            if not len(test):continue
            def source(ids):
                if np.intersect1d(test,ids).size:self.fail('queried a held role')
                return truth.ravel()[ids]
            out=fit(q,f,donor,folds,x,source,cal,1)
            np.testing.assert_array_equal(test,out[0])
            changed=truth.copy()
            changed[q,folds[q]==f]^=True
            chk=fit(q,f,donor,folds,x,lambda rows:changed.ravel()[rows],cal,1)
            np.testing.assert_allclose(out[1],chk[1],rtol=0,atol=0)
            self.assertEqual(out[2:6],chk[2:6])
            x2=x.copy()
            x2[q,folds[q]!=f]+=100
            new=fit(q,f,donor,folds,x2,source,cal,1)
            np.testing.assert_array_equal(out[1][1],new[1][1])
            self.assertFalse(np.allclose(out[1][0],new[1][0]))


if __name__=='__main__':unittest.main()
