import unittest
import numpy as np
from gaze_grid import position,table,Screen


class GazeTest(unittest.TestCase):
    def test_mask(self):
        q=np.zeros((2,4,3))
        q[:,3,2]=1
        q[0,:3,2]=[0,.1,.4]
        self.assertTrue(np.isnan(position(q)).all())
        np.testing.assert_allclose(position(q,False),[.05,.2])
        q[0,0,2]=1
        np.testing.assert_allclose(position(q),[.1,.4])
        q[0,1,2]=-1
        self.assertFalse(np.isnan(position(q,False)).all())
        self.assertTrue(np.isnan(position(q)).all())

    def test_geometry(self):
        u=table(4,5)@np.array([[.1,.13],[.18,.012],[.05,.22]])
        y=np.array([0,2,5,6,7,8,11,15,17])
        m=Screen.fit(4,5,y,u[y],u[y]+[.01,-.015])
        np.testing.assert_array_equal(m.scores(u).argmax(1),np.arange(len(u)))
        np.testing.assert_array_equal(m.scores([[np.nan,np.nan]]),np.zeros((1,20)))
        with self.assertRaises(ValueError):m.scores([[np.nan,.5]])
        with self.assertRaises(ValueError):m.scores([[np.inf,.5]])
        with self.assertRaises(ValueError):Screen.fit(4,5,np.arange(3),u[:3],u[:3])

    def test_shapes(self):
        for x in ([],[1,2,3],np.ones((2,3,2))):
            with self.assertRaises(ValueError):position(x)
        for r,c in [(0,1),(2,-1),(3,4.5)]:
            with self.assertRaises(ValueError):table(r,c)
