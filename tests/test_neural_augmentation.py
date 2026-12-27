import numpy as np
import unittest
import tempfile
import importlib.util
from pathlib import Path
from unittest.mock import patch
from neural_folds import place,PAIRS,path
from neural_augmentation import calibrate
from bci_audit import top

class JointNeural(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('torch')is not None,'optional neural tests')
    def test_inner_does_not_need_synthetic_arms(self):
        import torch
        import independent_net as net
        torch.set_num_threads(1)
        rng=np.random.default_rng(475)
        n=15
        a=dict(fold=np.arange(n)%5,person=np.arange(n),label=np.eye(4,dtype=bool)[np.arange(n)%4],
             real=rng.normal(size=(4*n,8,103)).astype('float32'))
        with tempfile.TemporaryDirectory()as d,patch.object(net,'BASE',Path(d)),patch.object(net,'EPOCHS',1):
            net.train('LCD',a,47201,1,'real',extra=3)
            with np.load(Path(d)/'s475out/LCD/47201_13.npz')as r:
                np.testing.assert_array_equal(r['holdout'],np.where(np.isin(a['fold'],[1,3]))[0])
                self.assertEqual(set(r.files),{'real','holdout','loss'})
                self.assertEqual(r['real'].shape,(6,4))
            with self.assertRaises(ValueError):net.train('LCD',a,47201,1,'clock',extra=3)

    def test_nested(self):
        f=np.arange(22)%5
        E=np.full((5,len(f),2),np.nan)
        for j,k in PAIRS+[(j,j)for j in range(5)]:
            idx=np.where((f==j)|(f==k))[0]
            v=np.column_stack([idx,np.full(len(idx),2**j|2**k)])
            place(E,f,v,j,k)
        for outer in range(5):
            np.testing.assert_array_equal(E[outer,:,0],np.arange(len(f)))
            np.testing.assert_array_equal(E[outer,:,1],(2**outer)|(2**f))
        with self.assertRaises(ValueError):place(E,f,v,4,4)
        with self.assertRaises(ValueError):path('VR',47201,2,1)
    def test_held_label_no_effect(self):
        r=np.random.default_rng(475)
        n,k=300,6
        E=r.normal(size=(n,k))
        y=E.argmax(1)
        t=np.arange(n)%5==2
        for d in [3,4]:
            z=r.normal(size=(n,k,d))
            S=[z[t,:,-2:],np.zeros_like(z[t,:,-2:])]
            out,_=calibrate(z,S,E,y,t)
            yp=np.where(t,(y+1)%k,y)
            other,_=calibrate(z,S,E,yp,t)
            for key in out:np.testing.assert_array_equal(out[key],other[key])
            np.testing.assert_allclose(out['joint_hidden'],out['same_clock'],atol=1e-12)
            for key in ['joint_explicit_neutral','joint_hidden_neutral','disjoint','calibrated']:
                np.testing.assert_array_equal(top(out[key]),top(E[t]))
if __name__=='__main__':unittest.main()
