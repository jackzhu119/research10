import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from rank_guard import RankGuard,process


class Guard(unittest.TestCase):
    def setUp(self):
        r=np.random.default_rng(596)
        self.y=(r.permuted(np.tile(np.arange(12),(8,1)),axis=1)<2)
        self.a=np.eye(6)[r.permuted(np.tile(np.arange(12),(3,1)),axis=1)%6]
        self.s=r.normal(size=(8,12))
        self.z=r.normal(size=(3,12))
        self.b=10*r.normal(size=12)

    def test_shift(self):
        m=RankGuard.fit(self.s,self.y)
        n=RankGuard.fit(self.s+self.b,self.y)
        self.assertAlmostEqual(m.beta,n.beta)
        np.testing.assert_allclose(n.offset-m.offset,self.b,atol=1.e-13)
        np.testing.assert_allclose(n.votes(self.z+self.b,self.a),m.votes(self.z,self.a),atol=1.e-13)
        for s,a,q in zip(self.z,self.a,m.votes(self.z,self.a)):
            np.testing.assert_allclose(m.votes(s,a),q,atol=1.e-13)
            np.testing.assert_allclose(n.apply((s+self.b)[:7]),m.apply(s[:7]),atol=1.e-13)

    def test_additive(self):
        s=3.5*self.y+np.arange(8)[:,None]+self.b
        m=RankGuard.fit(s,self.y)
        self.assertAlmostEqual(m.beta,3.5)
        u=self.y[0]*3.5
        np.testing.assert_allclose(m.apply(u+self.b+2),u+2-3.5,atol=1.e-13)
        z=self.z.copy()
        z[:,0]+=np.arange(len(z))
        self.assertFalse(np.allclose(m.votes(self.z,self.a),m.votes(z,self.a)))

    def test_dense_control(self):
        fit=RankGuard.fit(self.s,self.y)
        a=np.eye(12)[np.tile(np.arange(12),8)]
        d=np.repeat(np.eye(8)[:,:-1],12,axis=0)
        X=np.column_stack([a,d,self.y.ravel()])
        w=np.linalg.lstsq(X,self.s.ravel(),rcond=None)[0]
        self.assertAlmostEqual(fit.beta,w[-1])
        u=w[:12]-fit.offset
        self.assertAlmostEqual(float(np.ptp(u)),0.)

    def test_reject(self):
        repeat=np.tile(self.y[:1],(8,1))
        for y in [repeat,np.zeros_like(self.y),self.y[:1],1.1*self.y,self.y.T]:
            with self.assertRaises(ValueError):RankGuard.fit(self.s,y)
        m=RankGuard.fit(self.s,self.y)
        for z in [np.zeros(13),self.z+1j,np.array([np.nan])]:
            with self.assertRaises(ValueError):m.apply(z)
        for a in [self.a[1:],self.a[:-1,:,1:],self.a[0,:11],self.a/2,self.a*0]:
            with self.assertRaises(ValueError):m.votes(self.z,a)
        with self.assertRaises(ValueError):m.votes(self.z[:,:11],self.a[:,:11])
        with self.assertRaises(ValueError):m.offset[0]=3

    def test_file(self):
        with TemporaryDirectory()as d:
            p=Path(d)/'in.npz';q=Path(d)/'out.npz'
            np.savez(p,cal_scores=self.s,cal_flags=self.y,scores=self.z,layout=self.a)
            process(p,q)
            with np.load(q)as o:
                np.testing.assert_allclose(o['votes'],RankGuard.fit(self.s,self.y).votes(self.z,self.a))
            with self.assertRaises(FileExistsError):process(p,q)
            np.savez(p,cal_scores=self.s,cal_flags=self.y,scores=self.z,layout=self.a,truth=[1,2,3])
            with self.assertRaises(ValueError):process(p,q)
