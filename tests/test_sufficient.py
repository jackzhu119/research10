from unittest import TestCase
from test_observer import artificial
from inverse_data import process
from inverse_projection import project
from stream_input import STEP
from terminal_order import MODELS,trajectories
from controller import MAPS
import numpy as np

class PastMoments(TestCase):
    def test_projection_against_direct(self):
        rng=np.random.default_rng(728)
        item=artificial()
        meta,a,y,u,n,start=item
        _,z=process((0,item))
        maps=np.concatenate([np.array(list(MAPS.values())),rng.normal(size=(5,2,6))])
        x=[(d[STEP:STEP+t]@maps.reshape(-1,6).T).reshape(t,len(maps),2) for d,t in zip(a,n)]
        path=np.array([v.sum(axis=0) for v in trajectories(x,y,start)]).reshape(50,len(maps),7,2)
        for j,mode in enumerate(MODELS):
            q=z.design(mode)
            for k,w in enumerate(maps):
                np.testing.assert_allclose(project(q,w),path[:,k,j],atol=1e-10,rtol=1e-10)
    def test_censor_names_and_edges(self):
        item=artificial()
        _,s=process((1,item))
        item[3][:]=0;item[0].update(task='MI')
        _,t=process((1,item))
        for k in MODELS:
            a,b=s.design(k),t.design(k)
            np.testing.assert_array_equal(a.g,b.g)
            np.testing.assert_array_equal(a.cov,b.cov)
    def test_mean_preserving_shuffle(self):
        from inverse_stress import permute
        item=artificial()
        _,s=process((1,item))
        d=s.design('own')
        z,rate=permute(d,s.n,s.cmd,8771)
        self.assertGreater(rate,.25)
        np.testing.assert_array_equal(z.cov,d.cov)
        ratio=np.linalg.norm(z.g,axis=(1,2))/np.linalg.norm(d.g,axis=(1,2))
        for c in range(1,5):
            i=s.cmd==c
            np.testing.assert_allclose(np.sort(s.n[i]),np.sort((s.n*ratio)[i]))
