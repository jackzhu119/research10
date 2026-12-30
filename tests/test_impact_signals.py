from unittest import TestCase,skipUnless
from pathlib import Path
import tempfile,subprocess,shutil
import numpy as np
from clip_chain import chain,match
from personal_quiet import Personal,warning,hand_stats,load_cov


@skipUnless(shutil.which('g++'),'C++ compiler needed for exact sample test')
class Transitions(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.lib=Path(cls.tmp.name)/'implementation.so'
        source=Path(__file__).resolve().parents[1]/'src'/'clip_chain.cpp'
        subprocess.run(['g++','-std=c++17','-O2','-shared','-fPIC',str(source),'-o',str(cls.lib)],check=True)

    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def test_contact(self):
        r=np.random.default_rng(40)
        ticks=np.arange(16)*200
        stream=r.integers(-10,10,(3,5000),dtype=np.int16)
        x=stream[:,ticks[:,None]+np.arange(800)].reshape(-1,800)
        o=r.permutation(len(x))
        true=np.argsort(o).reshape(3,-1)
        a,b,d=match(x[o],true,self.lib)
        self.assertEqual(a['exact'],3)
        self.assertEqual(a['contacts'],45)
        self.assertEqual(a['extra'],0)
        self.assertEqual(a['missing'],0)
        self.assertEqual(set(d),{0,200})
        np.testing.assert_array_equal(b[np.argsort(b[:,0])],true[np.argsort(true[:,0])])
        for ctrl in [np.zeros_like(x),r.integers(-30,30,x.shape,dtype=np.int16)]:
            a,_,_=match(ctrl,true,self.lib)
            self.assertEqual(a['contacts'],0)
        with self.assertRaises(ValueError):chain(x.astype('i4'),self.lib)
        with self.assertRaises(ValueError):chain(x[:,:600],self.lib)

    def test_ambiguity(self):
        q=np.random.default_rng(3).integers(-100,100,1000,dtype='i2')
        x=np.stack([q[:800],q[200:],q[200:]])
        _,out,_,ambiguous=chain(x,self.lib)
        self.assertEqual(ambiguous,1)
        self.assertTrue((out<0).all())


def cov(n,d,seed):
    a=np.random.default_rng(seed).normal(size=(n,d,45))
    x=a@a.transpose(0,2,1)
    return x/x.trace(axis1=1,axis2=2)[:,None,None]


class Action(TestCase):
    def test_warning_with_imbalance(self):
        y=np.array([0,0,1,1,1,1])
        d=np.array([[0,1,1,0,1,1],[0,0,0,0,0,1],[0,1,1,1,0,0]],bool)
        h=hand_stats(y,d)
        np.testing.assert_allclose(h['gap'],[.25,-.75,0])
        np.testing.assert_allclose(h['lower'],[.5,.25,.5])
        for q in [[1,-1,1],[1,1,-1],[0,0,0]]:
            z=warning(h['gap'],q)
            np.testing.assert_allclose(z['gain']+z['regret'],h['ba']-h['lower'])
        np.testing.assert_allclose(warning(h['gap'],[1,-1,1])['hit'],[1,1,.5])
        with self.assertRaises(ValueError):hand_stats(y,d.astype(int))
        with self.assertRaises(ValueError):warning([1],[2])

    def test_unchanged_visit(self):
        for d in [2,5,6]:
            q=cov(20,d,4)
            p=Personal(cov(42,d,2),np.arange(42)%2,q)
            r=p.prepare(q)
            self.assertAlmostEqual(r['change'],0.)
            a=p.apply(cov(31,d,8),r)
            np.testing.assert_allclose(a['change'],a['raw'],atol=1.e-11)
            np.testing.assert_allclose(a['aligned'],a['raw'],atol=1.e-11)
            np.testing.assert_allclose(a['delayed'],a['raw'][20:]-a['raw'][:20].mean())
            with self.assertRaises(ValueError):p.prepare(q[1:])
            with self.assertRaises(ValueError):load_cov(-q)
            with self.assertRaises(ValueError):p.prepare(q*3)
