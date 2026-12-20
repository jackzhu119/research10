from unittest import TestCase
import numpy as np
from time_forecast import one_block,VIEWS,FIRST
class SequenceFeatures(TestCase):
    def test_unique_samples(self):
        sets=[]
        for key,relative in VIEWS.items():
            samples=set()
            for i in relative:
                end=4000+(i+FIRST)*40
                samples.update(range(end-160,end))
            self.assertEqual(len(samples),960)
            self.assertTrue(all(samples.isdisjoint(z) for z in sets))
            if key=='B':
                self.assertGreater(min(samples),1000)
                self.assertLess(max(samples),2000)
            sets.append(samples)
    def test_replace_current_and_future(self):
        rng=np.random.default_rng(113)
        d=rng.normal(size=(75,248,2));n=rng.integers(1,152,size=75)
        y=np.resize([1,2,3,4],75)
        u=rng.integers(0,5,size=75)
        def call():
            out=one_block(({},d,y,u,n,25,'H'))
            return [{k:v for k,v in r.items() if k!='W'} for r in out if r['run']==2 and r['slot']==3]
        # Opportunity index 27 after 25 warm-up events. Its prior axis is also vertical.
        a=call()
        self.assertEqual(len(a),1)
        d[27,1-FIRST:]=14.;d[28:]=15.
        u[27:]=(u[27:]+1)%5;y[28:]=1+y[28:]%4
        n[27:]=35
        self.assertEqual(a,call())
