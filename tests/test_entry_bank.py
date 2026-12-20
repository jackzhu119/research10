import unittest
from types import SimpleNamespace
import numpy as np
from clock_exit import Epochs
from entry_bank import terminal,rounded

class BankTests(unittest.TestCase):
    def test_terminal(self):
        rng=np.random.default_rng(11)
        y=np.tile([1,2,3,4],6)
        a=Epochs(np.repeat([1,2,3],8),y,np.full(24,150),list(rng.normal(size=(24,150,2))),0,2)
        m=SimpleNamespace(active=a)
        ending,buf=terminal(m)
        raw=np.concatenate(a.x);cmd=np.repeat(y,150)
        for j in [0,1]:
            u=np.concatenate([raw[cmd==k,j][-750:] for k in [1+2*j,2+2*j]])
            np.testing.assert_allclose(ending[-1,j],[u.mean(),u.std()])
        q,_=terminal(m,buf)
        np.testing.assert_allclose(q[0],ending[-1])
        np.testing.assert_allclose(rounded(q[0]),q[0],rtol=1e-5)
