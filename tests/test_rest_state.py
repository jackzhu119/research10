import io,sys,unittest,tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from mi_replay import SEVEN,pack,rest,epochs,Replay
from surviving_trial import Trial
from rest_state import State,Model,sites,main


class TestPooled(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base=Path(temp.name)
        u=np.random.default_rng(650)
        self.w=[]
        for d in (5,6):
            dims=((7,)if d==5 else ())+ (5,)
            a=u.normal(size=dims+(2,d,d))
            f=self.base/f'model{d+1}.npz'
            np.savez(f,tri=pack(a@a.swapaxes(-1,-2)+np.eye(d)),
                     scale=u.uniform(1.,20.,dims),d=d,channels=SEVEN)
            self.w.append(Model(f))
        self.small,self.large=self.w
        self.f=160
        self.q=u.normal(size=(7,21*self.f))
        self.x=u.normal(size=(4,7,3*self.f))

    def test_direct(self):
        for j,s in enumerate(SEVEN):
            a=np.delete(self.q,j,0)
            b=np.delete(self.x,j,1)
            names=sites(s)
            y=State.calibrate(self.small,a[::-1],names[::-1],self.f,s)
            self.assertEqual(y.values.nbytes,8)
            q=rest(a,names,self.f,names)
            c=epochs(b,names,self.f,names)
            expected=[]
            for fold in range(5):
                both=.9*np.concatenate([q,c])+.02*np.eye(5)
                raw=[]
                for inv in self.small.inv[j,fold]:
                    raw.append((np.log(np.linalg.eigvalsh(inv@both@inv))**2).sum(-1))
                f=(raw[0]-raw[1])/self.small.scale[j,fold]
                expected.append(f[20:]-f[:20].sum()/52.)
            np.testing.assert_allclose(y.waveform(b[:,::-1],names[::-1],self.f,s),np.mean(expected,0),atol=1.e-12,rtol=0)

    def test_after_quiet(self):
        ref=Replay.prepare(self.large.head,rest(self.q,SEVEN,self.f),rest_ready=True)
        state=State.calibrate(self.large,self.q[::-1],SEVEN[::-1],self.f)
        self.assertEqual(state.values.nbytes,232)
        for s in SEVEN+[None]:
            names=sites(s)
            x=self.x[:,[SEVEN.index(k)for k in names]]
            margin=state.waveform(x,names,self.f,s)
            expected=ref.activate(s).predict(epochs(x,names,self.f,names))
            np.testing.assert_allclose(margin,expected,atol=1.e-12,rtol=0)
            if s:
                t=Trial(self.f)
                t.push(self.x[0,:,:393],SEVEN,0)
                t.lose(s)
                t.push(x[0,:,393:],names,393)
                self.assertAlmostEqual(state.predict(t.covariance()[None],s)[0],expected[0],places=10)

    def test_bindings(self):
        for model,s in zip(self.w,('CP2',None)):
            path=self.base/'state.npz'
            names=sites(s)
            u=State.calibrate(model,self.q[:len(names)],names,self.f,s)
            u.save(path)
            with self.assertRaises(FileExistsError):u.save(path)
            with self.assertRaises(ValueError):State.load(self.w[model is self.small],path)
            w=State.load(model,path)
            np.testing.assert_array_equal(u.values,w.values)
            self.assertEqual(s,w.missing)
            with np.load(path)as z:
                self.assertEqual(set(z.files),{'values','fs','missing','version','model'})
                d=dict(z)
            for k,value in [('extra',np.arange(7)),('fs',0),('values',[np.nan]),('values',np.zeros(29)),
                            ('model','a'*64),('missing','UNKNOWN'),('version','old')]:
                buf=io.BytesIO()
                np.savez(buf,**{**d,k:value});buf.seek(0)
                with self.assertRaises(ValueError):State.load(model,buf)
            path.unlink()

    def test_sensors(self):
        names=SEVEN[:-1]
        y=State.calibrate(self.small,self.q[:6],names,self.f,'CP2')
        for wave,channels,f,s in [(self.x,SEVEN,self.f,None),(self.x,SEVEN,self.f,'CP2'),
                (self.x[:,:6],SEVEN[1:],self.f,'FC1'),(self.x[:,:6],names,128,'CP2'),
                (self.x[:,:6],names,self.f,'CP1'),(self.x[:,:6],names,self.f,'other'),
                (self.x[:,:6],names[:-1]+['C3'],self.f,'CP2'),
                (self.x[:,:6]*np.nan,names,self.f,'CP2')]:
            with self.assertRaises(ValueError):y.waveform(wave,channels,f,s)
        for m,q,n,f,s in [(self.small,self.q,SEVEN,160,None),(self.large,self.q[:6],names,160,'CP2'),
                (self.small,self.q[:6,:-1],names,160,'CP2'),(self.small,self.q,SEVEN,160,'CP2'),
                (self.large,self.q,SEVEN,160.1,None),(self.large,self.q,SEVEN,float('nan'),None),
                (self.small,self.q[1:],SEVEN[1:],160,'CP2')]:
            with self.assertRaises(ValueError):State.calibrate(m,q,n,f,s)

    def test_extra_data(self):
        f=self.base/'sample.npz'
        np.savez(f,rest=self.q,fs=160,names=SEVEN,labels=np.array([1]))
        with patch.object(sys,'argv',['replay','prepare',str(self.base/'model7.npz'),str(f),str(self.base/'out.npz')]):
            with self.assertRaises(ValueError):main()
        self.assertFalse((self.base/'out.npz').exists())
