from unittest import TestCase
import numpy as np
from test_observer import artificial
from forecast_stream import ForecastStream
from trial_risk import FEATURES
from end_to_end import representation,law,check_stream,apply
from stream_input import STRICT,packet

def bundle():
    rng=np.random.default_rng(19)
    names=FEATURES['Full']
    coef=dict(features=names,mean=rng.normal(size=len(names)).tolist(),scale=(1+rng.random(len(names))).tolist(),
              coefficients=(.1*rng.normal(size=(1+len(names),5))).tolist())
    return dict(head=coef,families={'example':[law(rng.normal(size=(2,6)),np.eye(2)[:,::-1],'own') for i in range(4)]})

class Standalone(TestCase):
    def test_predict_lifecycle(self):
        _,a,y,u,n,w=artificial()
        items=[packet(a,y,n,j) for j in range(50)]
        m=ForecastStream(bundle(),'example',items[:w],items[w:])
        with self.assertRaises(RuntimeError):m.finish(items[0][1])
        with self.assertRaises(ValueError):m.predict(y[50],a[50,:17])
        p=m.predict(y[50],a[50,STRICT])
        self.assertAlmostEqual(sum(p.values()),1.,places=13)
        with self.assertRaises(RuntimeError):m.predict(y[50],a[50,STRICT])
        with self.assertRaises(ValueError):m.finish(a[50,:152])
        self.assertEqual(m.finish(a[50,:151])[0],1.)
    def test_later_mutation(self):
        _,a,y,u,n,w=artificial()
        book=bundle()
        p,actions,loss,ind=check_stream(a,y,n,w,'example',book)
        data,res,com,ix=representation(a,y,n,w,book['families']['example'])
        np.testing.assert_allclose(p,apply(data,book['head']),atol=1e-13)
        np.testing.assert_array_equal(actions,res)
        np.testing.assert_allclose(com,loss,atol=1e-12)
        self.assertEqual(ix,ind[0])
        a[50,STRICT[-1]+1:]+=10.;n[50]=81;a[51:]+=4.;y[51:]=2;u[:]=0
        b=check_stream(a,y,n,w,'example',book)[0]
        np.testing.assert_array_equal(p[0],b[0])
