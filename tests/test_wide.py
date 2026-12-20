from unittest import TestCase
import numpy as np
from inverse_projection import Design,project,solve
from inverse_simulation import generate
from wide_data import Block,design_block,sub
from wide_inverse import estimation
from terminal_order import trajectories,MODELS

class WideInverse(TestCase):
    def test_independent_buffers(self):
        rng=np.random.default_rng(89)
        a=[rng.lognormal(size=(q,62)) for q in rng.integers(5,150,size=75)]
        y=np.resize([1,2,3,4],75)
        obj=Block(1,1,1,np.repeat([1,2,3],25),np.array(list(map(len,a))),y,y,None,a)
        w=rng.normal(size=(2,62))
        answer=np.array([v.sum(0) for v in trajectories([(x@w.T)[:,None,:] for x in a],y,25)])
        cols=rng.choice(62,15,replace=False)
        for m in ('own','H'):
            g,c=design_block(obj,3,m)
            d=Design(g,c,np.zeros(25),np.ones(25,bool))
            np.testing.assert_allclose(project(d,w),answer[25:,MODELS.index(m)],atol=1e-10)
            s=sub(d,cols)
            g2,c2=design_block(obj,3,m,cols)
            np.testing.assert_allclose(s.cov,c2,atol=1e-10)
            np.testing.assert_allclose(s.g,g2,atol=1e-10)
    def test_solvers_equal(self):
        _,y,c=generate(777,True,blocks=4)
        w,t,logs=estimation(c['stepped'],y,1777,threads=2,starts=3)
        b,runs=solve(c['stepped'],1777,starts=3)
        np.testing.assert_allclose(w,b['w'],atol=1e-12)
