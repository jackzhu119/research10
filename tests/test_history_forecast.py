import unittest
import numpy as np
from history_forecast import earlier,negative

class TestPast(unittest.TestCase):
    def test_first_and_previous(self):
        r=np.random.default_rng(901)
        x=r.normal(size=(15,4))
        for off in [0,1,2]:
            m=earlier(x,offset=off)
            for j in range(off+1,len(x)):
                np.testing.assert_allclose(m[:j],earlier(x[:j],offset=off),atol=1.e-15)
        v=np.eye(4)[[0,1,2,3,0]]*90
        out=np.exp(earlier(v))
        np.testing.assert_allclose(out[0],np.full(4,.25))
        np.testing.assert_allclose(out[1],[1/3,0,1/3,1/3],atol=1.e-14)
        np.testing.assert_allclose(out[3],[1,0,0,0],atol=1.e-14)
        np.testing.assert_allclose(out[4],out[0])
    def test_other_packet(self):
        y=np.array([0,1,2,3,2,1,0,3]);p=np.eye(4)[y]
        np.testing.assert_allclose(negative(y,p),[0,1,0,1,0,1,0,1])
