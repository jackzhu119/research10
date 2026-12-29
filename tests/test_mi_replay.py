"""S592: the expected input for a fault is physically smaller."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import unittest
from mi_replay import (Head,Stream,Replay,SEVEN,pack,covariance,rest,epochs,
                       order,branch,lift,norm)


class Portable(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(592)
        a=self.rng.normal(size=(5,2,6,6))
        self.h=Head(pack(a@a.swapaxes(-2,-1)+np.eye(6)),np.ones(5),6)
        self.r=covariance(self.rng.normal(size=(20,7,160)))
        self.raw=self.rng.normal(size=(30,7,160))
        self.c=covariance(self.raw)

    def test_stream_timing(self):
        for fs in [160,200,250,512,1000]:
            x=self.rng.normal(size=(7,3*fs))
            stream=Stream(SEVEN,fs)
            clean=stream.push(x)
            second=Stream(SEVEN,fs)
            chunks=np.concatenate([second.push(x[:,i:i+2])for i in range(0,x.shape[1],2)],axis=1)
            np.testing.assert_allclose(chunks,clean,rtol=0,atol=1.e-10)
            sub=Stream(SEVEN,fs)
            sub.push(x[:,:37])
            remain=sub.restrict(SEVEN[:-1])
            np.testing.assert_allclose(remain.push(x[:-1,37:]),clean[:-1,(37+stream.stride-1)//stream.stride:],atol=1.e-12)
            desired=covariance(clean[None,:,-stream.rate:])
            obtained=epochs(x[None,::-1],SEVEN[::-1],fs)
            np.testing.assert_allclose(obtained,desired,atol=1.e-10)

    def test_exact_marginals(self):
        r=self.r.mean(0);q=np.linalg.inv(r)
        for i,site in enumerate(SEVEN):
            p,b,t,d=branch(q,site)
            np.testing.assert_allclose(p@b,np.eye(5),atol=1.e-12)
            np.testing.assert_allclose(p@d,0.,atol=1.e-12)
            np.testing.assert_allclose(np.linalg.inv(p@r@p.T),t,atol=1.e-11)
            np.testing.assert_allclose(lift(p@r@p.T,b,t,d),r,atol=1.e-12)
            z=covariance(np.delete(self.raw,i,axis=1))
            ans=lift(z,b,t,d)
            np.testing.assert_allclose(norm(p@ans@p.T),z,atol=1.e-11)

    def test_quiet_only(self):
        a=Replay.prepare(self.h,self.r,rest_ready=True)
        b=Replay.prepare(self.h,self.r,self.r)
        c=Replay.prepare(self.h,self.r)
        np.testing.assert_array_equal(a.activate().scores(self.c),c.activate().scores(self.c))
        with self.assertRaises(ValueError):Replay.prepare(self.h,self.r,self.r,rest_ready=True)
        for j,ch in enumerate(SEVEN):
            z=covariance(np.delete(self.raw,j,axis=1))
            np.testing.assert_array_equal(a.activate(ch).scores(z),b.activate(ch).scores(z))
            with self.assertRaises(ValueError):a.activate(ch).predict(self.c)
            w=branch(a.q,ch)[0]
            r=norm(w@self.r@w.T)
            np.testing.assert_allclose(a.activate(ch).scores(r).mean(1),
                c.activate().scores(self.r).mean(1),atol=1e-10)

    def test_score_and_portable_state(self):
        m=Replay.prepare(self.h,self.r,self.c[:20])
        with TemporaryDirectory()as tmp:
            f=Path(tmp)/'visit.npz'
            m.save(f)
            z=Replay.load(f)
            with np.load(f,allow_pickle=False)as w:
                self.assertEqual(sum(w[k].nbytes for k in ('tri','scale','q','bias','offset')),2208)
                self.assertNotIn('history',w.files)
            with self.assertRaises(FileExistsError):m.save(f)
        for i,k in enumerate(SEVEN):
            measured=np.delete(self.raw,i,axis=1)
            v=z.activate(k);a=v.scores(covariance(measured))
            np.testing.assert_allclose(a[:,:20].mean(1),m.activate().scores(self.c[:20]).mean(1),atol=1.e-10)
            changed=measured+self.rng.normal(size=(30,1,160))
            np.testing.assert_allclose(a,v.scores(covariance(changed)),atol=1.e-10)
            np.testing.assert_allclose(a,m.activate(k).scores(covariance(measured)),atol=1.e-10)
            with self.assertRaises(ValueError):v.scores(self.c)

    def test_guardrails(self):
        with self.assertRaises(ValueError):Replay.prepare(self.h,self.r,self.c[:19])
        with self.assertRaises(ValueError):Replay.prepare(self.h,self.r).activate('FC1')
        with self.assertRaises(ValueError):Replay.prepare(self.h,self.r,self.c[:20]).activate('FC7')
        with self.assertRaises(ValueError):order(SEVEN[:-1]+['CZ'],SEVEN)
        with self.assertRaises(ValueError):Stream(SEVEN,0)
        x=self.rng.normal(size=(7,21000))
        ref=rest(x,SEVEN,1000)
        np.testing.assert_allclose(ref,rest(x[::-1],SEVEN[::-1],1000))
        with self.assertRaises(ValueError):rest(x[:,:20999],SEVEN,1000)
        x[2,20]=np.nan
        with self.assertRaises(ValueError):rest(x,SEVEN,1000)
        with self.assertRaises(ValueError):covariance(np.zeros((1,7,160)))
        with self.assertRaises(ValueError):Replay.prepare(self.h,self.r,np.repeat(np.diag([1,0,0,0,0,0])[None],20,0))


if __name__=='__main__':unittest.main()
