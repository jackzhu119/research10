import unittest
import numpy as np
from surviving_trial import Trial
from mi_replay import SEVEN,epochs,Head,Replay,covariance,pack


class AliveTest(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(642)

    def test_every_tick_at_160(self):
        fs=160
        x=self.rng.normal(size=(7,3*fs))
        for j,site in enumerate(SEVEN):
            smaller=np.delete(x,j,axis=0)
            names=[v for v in SEVEN if v!=site]
            ref=epochs(smaller[None],names,fs,names)[0]
            for t in range(3*fs+1):
                instance=Trial(fs)
                if t:instance.push(x[:,:t],SEVEN,0)
                instance.lose(site)
                if t<3*fs:instance.push(smaller[:,t:],names,t)
                err=np.max(abs(instance.covariance()-ref))
                self.assertLess(err,1.e-11)
                self.assertEqual(instance.readout_samples,fs)
                self.assertEqual(instance.numeric_bytes,(6+36+2*2*4*6)*8)

    def test_chunking_and_pre_loss_pollution(self):
        for fs in (128,250,512,1000):
            x=self.rng.normal(size=(7,3*fs))
            arr=x[1:]
            names=SEVEN[1:]
            ref=epochs(arr[None],names,fs,names)[0]
            for t in (0,1,4,5,6,fs+4,2*fs-1,2*fs,2*fs+1,2*fs+2,3*fs-1,3*fs):
                a=Trial(fs)
                for v,w in [(0,t),(t,3*fs)]:
                    vals=x if a.lost is None else arr
                    x[0]=self.rng.normal(size=x.shape[1])*10000
                    while v<w:
                        j=min(v+int(self.rng.integers(1,120)),w)
                        a.push(vals[:,v:j],a.channels,v);v=j
                    if a.lost is None:a.lose(' FC1 ')
                np.testing.assert_allclose(a.covariance(),ref,atol=1.e-12)
                self.assertEqual(a.readout_samples,200 if fs==1000 else fs)
                self.assertEqual(a.channels,tuple(names))

    def test_predictions(self):
        a=self.rng.normal(size=(5,2,6,6))
        h=Head(pack(a@a.swapaxes(-1,-2)+np.eye(6)),np.ones(5),6)
        q=covariance(self.rng.normal(size=(20,7,160)))
        model=Replay.prepare(h,q,rest_ready=True)
        raw=self.rng.normal(size=(7,3000))
        r=Trial(1000)
        r.push(raw[:,:2499],SEVEN,0)
        r.lose('CZ')
        self.assertEqual(r.readout_samples,100)
        r.push(np.delete(raw,3,axis=0)[:,2499:],r.channels,2499)
        ref=model.activate('CZ').predict(epochs(np.delete(raw,3,axis=0)[None],r.channels,1000,r.channels))
        self.assertLess(abs(r.predict(model)-ref[0]),1.e-11)
        intact=Trial(1000)
        intact.push(raw,SEVEN,0)
        np.testing.assert_allclose(intact.covariance(),epochs(raw[None],SEVEN,1000)[0],atol=1.e-12)

    def test_errors(self):
        r=Trial(1000)
        for fs in (0,-1,80,True,512.5):
            with self.assertRaises(ValueError):Trial(fs)
        x=np.ones((7,20))
        for z,n,k in [(x,SEVEN[::-1],0),(x,SEVEN,1),(x*np.nan,SEVEN,0),(x[:,:0],SEVEN,0)]:
            with self.assertRaises(ValueError):r.push(z,n,k)
        self.assertEqual(r.tick,0)
        with self.assertRaises(ValueError):r.covariance()
        with self.assertRaises(ValueError):r.lose('C9')
        r.lose('C3')
        with self.assertRaises(ValueError):r.lose('C4')
        with self.assertRaises(ValueError):r.push(x,SEVEN,0)
        with self.assertRaises(ValueError):r.push(np.ones((6,3001)),r.channels,0)
        r.push(x[:6],r.channels,0)
        with self.assertRaises(ValueError):r.push(x[:6],r.channels,0)
