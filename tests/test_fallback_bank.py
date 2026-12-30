import unittest
from itertools import product
from io import BytesIO
import numpy as np
from scipy.linalg import helmert
from cue_check import audit,nomination,direction
from fallback_bank import Bank,CHANNELS,TAGS,WIDTH,ordered
from power_state import Fitted
from rest_mdm import normalize


class Votes(unittest.TestCase):
    def test_all(self):
        for p in product([0,1],repeat=10):
            r=nomination(p)
            assert r==(None if sum(p)==5 else int(sum(p)<5))
            assert direction(p)==np.sign(sum(p)-5)

    def test_unequal(self):
        for n in range(2,6):
            for y in product([0,1],repeat=n):
                if len(set(y))<2:continue
                for p in product([0,1],repeat=n):
                    for d in [-1,0,1]:
                        r=audit(y,p,d)
                        a=0 if d>0 else 1
                        expected=float(p[y.index(a)]!=a)
                        if d:self.assertEqual(r['first_error'],expected)
                        else:self.assertEqual(r['first_error'],r['first_random'])
                        self.assertAlmostEqual(r['error']-r['random'],d*r['gap']/2)
                        self.assertAlmostEqual(r['output_imbalance'],r['correction']+r['gap'])

    def test_invalid(self):
        for p in [[1]*9,[1]*9+[2],np.ones(10,float),np.ones((2,5),int)]:
            with self.assertRaises(ValueError):nomination(p)
        with self.assertRaises(ValueError):audit([0,0],[0,1],1)


class Fallback(unittest.TestCase):
    def test_measured(self):
        rng=np.random.default_rng(676)
        x=rng.normal(size=(96,7,52))
        y=rng.permutation(np.arange(52)%2)
        x[:52,3,:]*=(1+.2*y[:,None])
        def get(z):
            u=helmert(z.shape[1])@(z-z.mean(-1,keepdims=True))
            return normalize(u@u.transpose(0,2,1))
        a=get(x)
        for k in ['csp','tangent']:
            b=Bank.fit(a[:52],y,CHANNELS,k,a[52:72])
            raw=Bank.fit(a[:52],y,CHANNELS,k)
            np.testing.assert_array_equal(b.coefficients,raw.coefficients)
            self.assertEqual(b.coefficients.size,WIDTH[k]*7)
            for j,t in enumerate(TAGS):
                z=get(np.delete(x,j,axis=1))
                h=Fitted(z[:52],y,z[52:72],k)
                for align in [False,True]:
                    for single in [False,True]:
                        v=b.compact(align,single)
                        buf=v.serialize()
                        r=Bank.restore(buf)
                        self.assertEqual(buf,r.serialize())
                        qt=z[72:92]if align else None
                        out=r.score(z[92:],t,qt)
                        ref=h.align(qt,z[92:])if align else h.score(z[92:])
                        np.testing.assert_allclose(out,ref,atol=2.e-5 if single else 1.e-9,rtol=0)
                with self.assertRaises(ValueError):raw.score(z[92:],t,z[72:92])
                with self.assertRaises(ValueError):raw.score(z[92:],t[::-1])
                with self.assertRaises(ValueError):raw.score(a[92:],t)
            with np.load(BytesIO(b.serialize()))as f:kwargs=dict(f)
            def bad(**values):
                s=BytesIO()
                np.savez(s,**(kwargs|values))
                with self.assertRaises(ValueError):Bank.restore(s.getvalue())
            bad(extra=0);bad(version='wrong');bad(sites=TAGS[::-1]);bad(coefficients=b.coefficients[:6])
            bad(coefficients=b.coefficients*np.nan);bad(anchor=-b.anchor)
            with self.assertRaises(ValueError):Bank.fit(a[:52],y,CHANNELS[::-1],k)
            with self.assertRaises(ValueError):Bank.fit(a[:52],np.zeros_like(y),CHANNELS,k)
            with self.assertRaises(ValueError):Bank.fit(a[:52],y,CHANNELS,k,a[52:71])


if __name__=='__main__':unittest.main()
