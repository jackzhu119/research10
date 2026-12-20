from unittest import TestCase
import numpy as np
from inverse_projection import project,score,edges
from inverse_simulation import generate
from blind_sparse import fast_project,many_costs,Center,by_model,name
from stop_mixture import block_cost

class AnonymousSearch(TestCase):
    def test_skipping_zeros(self):
        r=np.random.default_rng(52001)
        w,y,cases=generate(416,False,blocks=6)
        d=cases['stepped']
        bank=[]
        for rows in [w,*r.normal(size=(6,*w.shape))]:
            rows=rows.copy()
            rows[:,1::2]=0
            np.testing.assert_allclose(fast_project(d,rows),project(d,rows),atol=1e-11)
            bank.append(Center('x',rows))
        q=by_model({'x':d},bank)
        for j,v in enumerate(bank):
            np.testing.assert_allclose(q[:,j],block_cost(d,v.w),atol=1e-12)
        t=name({'x':d},y,bank[:2],np.zeros(6,int))
        self.assertEqual(len(t[1]),8)
    def test_blind_permutation(self):
        w,y,cases=generate(417,True,blocks=5)
        z=cases['stepped']
        r=np.random.default_rng(11).permutation(w.shape[1])
        other=z.transform(np.eye(len(r))[:,r])
        np.testing.assert_allclose(many_costs(z,[w]),many_costs(other,[w[:,r]]),atol=1e-12)
