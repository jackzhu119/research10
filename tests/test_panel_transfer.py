import sys,unittest
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/k)for k in ['src','audit']]
from panel_transfer import *

class PanelTests(unittest.TestCase):
    def test_centering(self):
        rng=np.random.default_rng(2993)
        for k,mode in [(12,'axis'),(12,'unstructured'),(36,'axis')]:
            ids=np.concatenate([rng.permutation(k)for _ in range(4)])
            B=masks(ids,k,mode).astype(float)
            A,g=layout(ids,mode)
            y=B+rng.normal(size=(len(np.unique(g)),B.shape[1]))[g]
            q=scores(ids,y,mode)
            np.testing.assert_allclose(q,A.T@A,atol=1.e-11)
            np.testing.assert_array_equal(q.argmax(0),np.arange(len(q)))
            self.assertAlmostEqual(stats(q[:,1],1)['hit'],1.)
            self.assertAlmostEqual(stats(scores(ids,0*y,mode)[:,1],1)['hit'],1/len(q))
    def test_sites(self):
        from response_pairs import SCALP
        from spell_blind import sensor_view
        names=SCALP+('Cz',)
        x=np.random.default_rng(548).normal(size=(5,7,len(names)))
        a=sensor_view(x,names,COMMON)
        np.testing.assert_allclose(a,sensor_view((x+2.)[...,::-1],names[::-1],COMMON),atol=1.e-13)
        self.assertEqual(a.shape,(5,35))
if __name__=='__main__':unittest.main()
