"""Synthetic constraints and real-history invariances, with no datasets required."""
import unittest
import numpy as np
from terminal_order import (MODELS,trajectories,measurements,radial,costs,weights,choices)
from replay import Replay

class Timing(unittest.TestCase):
    def test_common_bound(self):
        # Simulate 3 early terminations and one capped trial.
        before=np.array([[.8,.8],[.9,1.3],[.6,.6],[.85,.9]])
        end=np.array([[1.1,1.1],[1.,1.],[1.2,1.2],[.6,.6]])
        n=np.array([12,34,55,151])
        a=costs(before,end,before,n)
        self.assertEqual(a['order'][0],0)
        self.assertGreater(a['order'][1],0)
        np.testing.assert_array_equal(weights(a['order']),[1,0])
        b=costs(10*before,10*end,10*before,n)
        for k in b:np.testing.assert_allclose(a[k],b[k])
        # Censoring is by administrative horizon, never by edge labels.
        c=costs(before,end,before,n*0+151)
        np.testing.assert_array_equal(weights(c['order']),[.5,.5])
    def test_symmetry(self):
        x=np.random.default_rng(77).normal(size=(69,8,2))
        p,r,rev=radial(x)
        np.testing.assert_allclose(rev,radial(x[::-1])[0],atol=1e-12)
        for z in [-x,x[:,:,::-1],x*np.array([1,-1])]:
            np.testing.assert_allclose(radial(x),radial(z),atol=1e-12)
    def test_causal_predictions(self):
        rng=np.random.default_rng(604)
        x=[rng.normal(size=(n,2,2)) for n in rng.integers(1,152,75)]
        y=rng.permutation(np.resize(np.arange(1,5),75))
        steps=list(trajectories(x,y,25))
        # Independently reproduce every candidate with the streaming S26 state.
        for j in range(2):
            state=Replay(2)
            for i,q in enumerate(x):
                v=q[:,j,:]
                if i>=25:
                    scores=state.predict(v)
                    z=choices(steps[i-25].sum(0))
                    for a,m in enumerate(MODELS):
                        np.testing.assert_array_equal(z[7*j+a],scores[m])
                state.observe(y[i],v)
        for i in [25,47,50,71,74]:
            u=y.copy()
            u[i:]=1+u[i:]%4
            perturbed=[z.copy() for z in x]
            for a in perturbed[i+1:]:a[:]=rng.normal(size=a.shape)
            alt=list(trajectories(perturbed,u,25))
            for j in range(i-25+1):np.testing.assert_array_equal(steps[j],alt[j])
            if len(x[i])>25:
                perturbed[i]=perturbed[i][:25]
                w=list(trajectories(perturbed,u,25))
                np.testing.assert_array_equal(steps[i-25][:25],w[i-25])
    def test_terminal_is_not_a_future_forecast(self):
        # Arbitrarily lengthen later trials. Earlier decisions cannot change.
        x=[np.arange(100.).reshape(-1,1,2)+i for i in range(60)]
        y=np.resize(np.arange(1,5),60)
        a=measurements(trajectories(x,y,25))
        x[50]=np.tile(x[50],(2,1,1))
        b=measurements(trajectories(x,y,25))
        for k in a:np.testing.assert_array_equal(a[k][:25],b[k][:25])

if __name__=='__main__':unittest.main()
