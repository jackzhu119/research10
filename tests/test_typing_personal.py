import unittest
import numpy as np
from types import SimpleNamespace as Item
from typing_personal import eligible,predict
from typing_reconcile import decode_edf,independent
from bin_control import fixed_map,project
from erp_extract import eeg_view


class Recompute(unittest.TestCase):
    def test_corrupt_edf(self):
        with self.assertRaises(ValueError):decode_edf(b' '*256)

    def test_support_and_scales(self):
        x=np.random.default_rng(505).normal(size=(1344,8)).astype('float32')
        t=np.array([51,128,777,1190])
        u=independent(x,t)
        e,q,*_=fixed_map(256)
        v=x[t[:,None]+np.arange(e[0],e[-1])]
        np.testing.assert_allclose(u['post'],project(v,q,True)[0],atol=1.e-6)
        np.testing.assert_allclose(u['coarse'],eeg_view(x,dict(rate=256,tick=t))['x'],atol=1.e-6)
        p=v[:,:,3].astype(float)
        np.testing.assert_allclose(u['raw'],p-p[:,:q[4]].mean(1,keepdims=True),atol=1.e-14)

    def test_paired_regimes(self):
        pool=[Item(tag=t,prompt=c,person=i,key=(t,c,i))for t in range(3)for c in range(2)for i in range(11)]
        a=pool[0]
        self.assertEqual(len(eligible(a,pool,'other_people')),20)
        self.assertEqual([k.key for k in eligible(a,pool,'own_same_mode')],[(0,1,0)])
        self.assertEqual([k.key for k in eligible(a,pool,'own_other_modes')],[(1,1,0),(2,1,0)])
        with self.assertRaises(ValueError):eligible(a,pool,'other')
        with self.assertRaises(ValueError):predict([a],a)
        with self.assertRaises(ValueError):predict([],a)
