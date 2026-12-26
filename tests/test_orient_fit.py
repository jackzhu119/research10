import sys,unittest
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/t)for t in ['src','audit']]
import numpy as np
from orientation import geometry
from orient_fit import fit,second,predictability

class LearnOrientation(unittest.TestCase):
    def test_blind_sign(self):
        rng=np.random.default_rng(1941)
        k=4;p=8;h=rng.normal(size=p);anchor=-h
        def generate():
            m=(rng.normal(size=(1,k,p))+rng.normal(size=(k,1,p))).reshape(k*k,p)
            state=m+geometry(k,rng.permutation(k))[:,None]*h
            return [x+.2*rng.normal(size=(5+i%4,p))for i,x in enumerate(state)]
        z=[generate()for i in range(11)]
        z[0][1]=z[0][1][:2]
        self.assertFalse(predictability(z[0]))
        def run(R):
            groups=[[x@R for x in y]for y in z]
            _,w,g,s,v=fit(groups[:5],list(enumerate(groups[5:8])),list(enumerate(groups[8:])),anchor)
            self.assertEqual(g['n_vector'],4)
            for m in ('moment','vector'):
                self.assertGreater((h@R)@w[m],0.)
            return w
        original=run(np.eye(p))
        self.assertLess(h@original['anatomy'],0.)
        for mat in [-np.eye(p),np.linalg.qr(rng.normal(size=(p,p)))[0]]:
            other=run(mat)
            for k in ('moment','vector','raw_sign','raw_vector'):
                np.testing.assert_allclose(original[k],mat@other[k],atol=1.e-10)
        z[0][1]=z[0][1][:1]
        with self.assertRaises(ValueError):second(z[0])
if __name__=='__main__':unittest.main()
