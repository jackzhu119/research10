import numpy as np
import unittest
from scipy.optimize import minimize
from balance_projection import project,reversal,design

class Cone(unittest.TestCase):
    def test_all_and_none(self):
        for n in [1,3,7]:
            np.testing.assert_array_equal(project(np.empty((n,0))),np.ones(n))
            np.testing.assert_array_equal(project(np.ones((n,1))),np.zeros(n))
        z=np.array([[-1],[-1],[1],[1.]])
        w=project(z)
        self.assertAlmostEqual(reversal(z,np.full(4,1.),w),0)
        self.assertAlmostEqual(reversal(z,np.full(4,-1.),w),1)
        self.assertAlmostEqual(reversal(z,np.array([1.,0,1,0]),w),.5)
    def test_independent_primal(self):
        r=np.random.default_rng(223)
        for n,k in [(8,2),(16,3),(30,7)]:
            for _ in range(12):
                x=r.standard_normal((n,k));x-=x.mean(0)
                w=project(x)
                y=r.normal(size=n)+.8
                if y@w<=0:y+=1
                # Solve the inequality projection directly in weights without the polar representation.
                sol=minimize(lambda a:.5*((a-1)@(a-1)),np.zeros(n),jac=lambda a:a-1,method='SLSQP',
                    bounds=[(0,None)]*n,constraints=[dict(type='eq',fun=lambda a:x.T@a,jac=lambda a:x.T),
                   dict(type='ineq',fun=lambda a:-y@a,jac=lambda a:-y)],options={'ftol':1e-12,'maxiter':200})
                self.assertTrue(sol.success)
                self.assertAlmostEqual(reversal(x,y,w),np.dot(sol.x,sol.x)/n,places=6)
    def test_scale_invariance(self):
        rng=np.random.default_rng(218);y=np.repeat([1,-1],60);m=np.tile([1,-1],60)
        d=np.tile(np.repeat([1,2],30),2);g=rng.normal(size=(120,4))
        z=design(d,y,m,g);u=project(z)
        np.testing.assert_allclose(u@z,0,atol=1e-9)
        np.testing.assert_allclose(u,project(design(d,y,m,1e4+g*3)),atol=1e-8)
        np.testing.assert_allclose(project(np.column_stack([z,z])),u,atol=1e-8)
        self.assertGreater(u.sum(),0)
        self.assertAlmostEqual(u.sum(),u@u)
