from unittest import TestCase
from dataclasses import replace
import numpy as np
from wide_data import Block
from wide_moments import assemble
from learned_laws import Center,choose
from blind_sparse import route
from octave import process,fields,signs

class Bands(TestCase):
    def setUp(self):
        r=np.random.default_rng(98761)
        n=r.integers(10,152,size=75)
        x=[r.lognormal(size=(v,6)) for v in n]
        y=np.resize([1,2,3,4],75)
        self.b=Block(1,1,1,np.repeat([1,2,3],25),n,y,y,r.lognormal(size=(75,3,6,3)),x)
        self.models=[Center(m,r.normal(size=(2,6))) for m in ['H','own','P','V','F','frozen_H','frozen_P']]
    def test_forecast_does_not_consume_future(self):
        q=self.b;w=self.models[0]
        p=q.pre.copy();p[58:]=p[58:]*5
        x=q.steps[:57]+[t*2 for t in q.steps[57:]]
        b=replace(q,steps=x,actual=np.zeros(len(q.actual)),pre=p)
        self.assertEqual(process(q,w)[:8],process(b,w)[:8])
        self.assertNotEqual(process(q,w)[8:],process(b,w)[8:])
        self.assertEqual(choose(b,self.models)[0],choose(q,self.models)[0])
    def test_roles(self):
        np.testing.assert_array_equal(signs([1,1,2,3,4,4,3],[0,3,4,1,2,3,4]),[0,1,-1,1,-1,0,0])
    def test_route(self):
        loc,cost=choose(self.b,self.models)
        expected=route(assemble([self.b],2),self.models)[0]
        self.assertEqual(loc,expected.argmin())
        np.testing.assert_allclose(cost,expected,atol=1e-10)
