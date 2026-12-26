import sys
import unittest
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'src'),str(root/'audit')]
from appliance_eeg import route,design,candidate_models,regularized_direction,hit,bins
from sklearn.covariance import oas


class TestEvidence(unittest.TestCase):
    def test_routing(self):
        rng=np.random.default_rng(88)
        ids=np.stack([[rng.permutation(4) for j in range(10)] for _ in range(60)])
        z=rng.normal(size=ids.shape)
        y=ids[:,0,0]
        a,b=route(z,ids,4)
        self.assertTrue(np.array_equal(np.take_along_axis(a,ids,2),z))
        qs=(b+1)%4
        X=design(qs,4)
        self.assertEqual(X.shape,(60,4,40))
        model,cyc,w=candidate_models(a,b,y,a,b,4)
        self.assertEqual(hit(model['order'],y).mean(),1)
        self.assertAlmostEqual(hit(model['sym_order'],y).mean(),.25)
        np.testing.assert_allclose(cyc[1],model['wrong_order'],atol=1e-10)
        np.testing.assert_allclose(cyc.mean(0),model['sym_joint'],atol=1e-10)
        self.assertTrue(np.array_equal(route(np.roll(z,2,2),np.roll(ids,2,2),4)[0],a))
        ids[0,0]=1
        with self.assertRaises(ValueError):route(z,ids,4)

    def test_direction(self):
        rng=np.random.default_rng(9)
        a=rng.normal(size=(120,7))
        y=rng.random(120)<.25
        a[:,0]*=8
        p=np.stack([a[y==j].mean(0) for j in (False,True)])
        C=oas(a-p[y.astype(int)],assume_centered=True)[0]
        w=np.linalg.solve(C,p[1]-p[0])
        np.testing.assert_allclose(w,regularized_direction(a,y),atol=1e-10)

    def test_eeg_no_id(self):
        rng=np.random.default_rng(1)
        x=rng.normal(size=(6,40,30,31))
        for key in ['pre','post']:
            ref=bins(x,key)
            np.testing.assert_allclose(ref[:,::-1],bins(x[:,::-1],key),atol=1e-10)
            np.testing.assert_allclose(ref,bins(x*8.3+10,key),atol=1e-10)
        m=x.copy()
        m[:,:,10:]=1000
        self.assertTrue(np.array_equal(bins(x,'pre'),bins(m,'pre')))
