import unittest
import numpy as np
from terminal_projection import channels,project,sketch
from terminal_finite import varied,exhaust,extreme

class ProjectionTests(unittest.TestCase):
    def test_masks(self):
        self.assertEqual(exhaust(2,2)['tables'],36)
        self.assertEqual(len(varied(10)),10)
        # Four directions always go to the antipode. Flag alone cannot expose which wrong side.
        w=np.eye(4)[[1,0,3,2]];W=np.c_[np.zeros(4),w]
        a=extreme(W,np.ones(4)/4)
        np.testing.assert_allclose(a,[0,np.log2(4/3),2,2],atol=1.e-12)
    def test_silence(self):
        W=np.c_[np.ones(3),np.zeros((3,3))]
        np.testing.assert_allclose(extreme(W,np.ones(3)/3),0.)
        w=np.c_[np.zeros(3),np.eye(3)]
        np.testing.assert_allclose(extreme(w,np.ones(3)/3),np.log2(3))
    def test_controls(self):
        mask=channels(2)['flag']
        w=np.array([[2,1,1],[2,0,2]])
        s=project(*sketch(w,mask),mask)
        np.testing.assert_allclose(s.channel,w/4)
        with self.assertRaises(ValueError):project([[1,2],[2,2]],[3,1],mask)
        with self.assertRaises(ValueError):project([[2,1],[1,2]],[1,1],[0,1,3])
