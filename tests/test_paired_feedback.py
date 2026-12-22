import unittest
import numpy as np
from native_signal import History
from paired_feedback import prefixes,first_images,Reader,votes
from paired_feedback_eval import generate

class TestPairs(unittest.TestCase):
    def test_literal_affine_and_tilt(self):
        rng=np.random.default_rng(168)
        x=[rng.normal(size=rng.integers(2,10)) for _ in range(14)]
        for cap in [2,7,20,40,500]:
            for n in range(2,15):
                out=prefixes(x[:n],cap)
                for code in range(1<<((n-1)//2)):
                    h=History(length=cap);tilt=0
                    for k,q in enumerate(x[:n]):
                        b=(code>>(k//2-1))&1 if k>=2 else 0
                        h.observe(b^(k%2),q)
                        if k%2:tilt+=(x[k-1].mean()-q.mean())*(1-2*b)
                    np.testing.assert_allclose(out[:,code],[*h.affine(),tilt],rtol=1e-11,atol=1e-11)
    def test_no_future_or_global_flip(self):
        rng=np.random.default_rng(171)
        x=rng.normal(size=(14,17));z=np.arange(7)%2
        y=np.column_stack([z,1-z]).ravel()
        def stream(labels):
            h=History(length=75);p=[]
            for k,v in zip(labels,x):
                mu,sd=h.affine()
                p.append(np.floor(np.clip(2047.5+54.6*(v[0]-mu)/sd,204.75,3890.25)))
                h.observe(int(k),v)
            return np.array(p)
        d=stream(y)
        np.testing.assert_array_equal(d,stream(1-y))
        q=list(generate(x,d,75,54.6,0))
        for j,direct,masks in q:
            for method,((hard,mode,tilt),m) in masks.items():
                if hard:self.assertEqual(hard,1-2*y[2*j+1])
                self.assertTrue(m[sum(int(b)<<k for k,b in enumerate(z[1:j+1]))])
                # No reference orientation -> exactly opposite votes.
                opp=votes(m,np.zeros(len(m)),1)
                self.assertEqual(opp[:2],(-hard,-mode))
            t=list(x[:2*j+2]);t[-1]=t[-1][:1]
            replay=list(generate(t,d,75,54.6,0))[-1][2]
            for key in replay:
                self.assertEqual(replay[key][0],masks[key][0])
                np.testing.assert_array_equal(replay[key][1],masks[key][1])
    def test_no_repair(self):
        rng=np.random.default_rng(169)
        x=rng.normal(size=(4,5));r=Reader(x[:2],12,54.6)
        m,s=r.observe(x[2],2047.,x[3,0],2047.5)
        self.assertEqual(votes(m['open'],s,1),(0,0,0))
        with self.assertRaises(RuntimeError):r.observe(x[2],2047.,x[3,0],2047.5)
        with self.assertRaises(ValueError):first_images(prefixes(x[:2],12),x[3],54.6)
