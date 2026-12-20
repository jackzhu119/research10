from unittest import TestCase
import numpy as np
from scipy.optimize._numdiff import approx_derivative
from inverse_projection import Objective,unit,project,score,cosines,orient,edges,ORIENTATIONS
from inverse_simulation import generate

class DictionaryFree(TestCase):
    def test_gradient_nuisances(self):
        for shared in (False,True):
            w,c,cases=generate(941,shared,blocks=4)
            data=cases['stepped']
            obj=Objective(data)
            rng=np.random.default_rng(881)
            b=rng.normal(size=w.size)
            f,g=obj(b)
            diff=approx_derivative(lambda a:obj(a)[0],b,method='3-point')
            np.testing.assert_allclose(g,diff.ravel(),rtol=1e-5,atol=1e-8)
            self.assertAlmostEqual(score(data,obj.original(b)),f,places=11)
            self.assertAlmostEqual(score(data,w),score(data,np.diag([-3,19])@w),places=12)
            A=np.linalg.qr(rng.normal(size=(6,6)))[0]
            np.testing.assert_allclose(project(data,w),project(data.transform(A),w@A),atol=1e-11)
            self.assertLess(score(cases['continuous'],w),1e-20)
            if shared:self.assertAlmostEqual(score(data,w),score(data,w[::-1]),places=12)
    def test_orbit(self):
        rng=np.random.default_rng(105)
        v=rng.normal(size=(100,2))
        w=rng.normal(size=(2,6))
        for a in ORIENTATIONS:
            labels=edges(v@a)
            r,h=orient(v,labels,np.ones(100,bool))
            self.assertEqual(len(r),1)
            np.testing.assert_array_equal(r[0],a)
            np.testing.assert_allclose(cosines(w,a@w),1.)
