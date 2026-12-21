import unittest
import numpy as np
from reflect_pause import reflection,center
from pause_transfer import LEADS,extract,anatomical
from mi_four import covs
from multisite_source import WIDE

class TestSpatial(unittest.TestCase):
    def test_basis(self):
        rng=np.random.default_rng(4)
        raw=rng.normal(size=(10,14,160))
        flip=[3,2,1,0,8,7,6,5,4,13,12,11,10,9]
        M=reflection()
        np.testing.assert_allclose(M@covs(raw)@M.T,covs(raw[:,flip]),atol=1.e-13)
    def test_lead(self):
        raw=np.random.default_rng(5).normal(size=(len(LEADS),160*9))
        a,b=extract(raw,160,np.array([0]))
        raw[:,160*6:]=1.e10
        x,y=extract(raw,160,np.array([0]))
        np.testing.assert_array_equal(a,x);np.testing.assert_array_equal(b,y)
    def test_history(self):
        x=np.arange(12,dtype=float)
        z=center(x,np.repeat([0,1],6))
        np.testing.assert_allclose(z,[0,1,1.5,2.5,2.5,3.5,6,7,1.5,2.5,2.5,3.5])
