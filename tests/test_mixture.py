from unittest import TestCase
import numpy as np
from inverse_projection import score,project,edges
from inverse_simulation import generate
from stop_mixture import block_cost,greedy,forecast
from mixed_evaluation import adjusted_rand,match

class LatentTasks(TestCase):
    def test_costs_do_not_use_labels(self):
        w,y,cases=generate(415,False,blocks=6)
        t=cases['stepped']
        q=block_cost(t,w)
        self.assertAlmostEqual(q.mean(),score(t,w),places=12)
        p,z=forecast(t,[w],[np.eye(2)[None,...]],np.zeros(len(q),int))
        np.testing.assert_array_equal(p.argmax(1)+1,edges(project(t,w)))
        np.testing.assert_allclose(q,z)
    def test_group_invariance(self):
        m=np.diag([6,7,8])[[2,0,1]]
        self.assertAlmostEqual(adjusted_rand(m),1.)
        np.testing.assert_array_equal(match(m,np.array(['a','b','c'])),['c','a','b'])
        g=greedy(np.array([[0.,1.,3.],[.2,.9,2.],[3.,.5,.1]]),2)
        self.assertEqual(len(np.unique(g)),2)
