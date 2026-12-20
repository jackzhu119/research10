from unittest import TestCase
import numpy as np
from wide_data import Block,design_block
from wide_moments import assemble,MODES
from inverse_data import moments
from inverse_projection import project
from terminal_order import trajectories,MODELS

class AllBuffers(TestCase):
    def test_crosscheck(self):
        r=np.random.default_rng(51001)
        for warm in [23,25]:
            n=r.integers(5,152,size=warm+50)
            y=np.resize([1,2,3,4],len(n))
            a=[r.lognormal(size=(q,7)) for q in n]
            obj=Block(1,1,1,np.repeat([1,2,3],[warm,25,25]),n,y,y,None,a)
            w=r.normal(size=(2,7))
            answer=np.array([v.sum(0) for v in trajectories([(x@w.T)[:,None,:] for x in a],y,warm)])
            u,v=moments(np.concatenate(a),n,y,warm)
            for run in [2,3]:
                data=assemble([obj],run)
                sl=slice((run-2)*25,(run-1)*25)
                np.testing.assert_allclose(data.mean[:,:3],u[sl],atol=1e-11)
                np.testing.assert_allclose(data.second[:,:3],v[sl],atol=1e-10)
                for mode in MODES:
                    d=data.design(mode)
                    np.testing.assert_allclose(project(d,w),answer[sl,MODELS.index(mode)],atol=1e-9)
                    if mode in ('H','own'):
                        g,c=design_block(obj,run,mode,np.arange(7))
                        np.testing.assert_allclose(g,d.g,atol=1e-10)
                        np.testing.assert_allclose(c,d.cov,atol=1e-10)
