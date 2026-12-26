import unittest
from pathlib import Path
import sys
import numpy as np
base=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(base/'src'),str(base/'audit')]
from single_display import design
from single_response import signal,prior
from single_test import targetscores,score,target
from attention_eval import calculate,outcome
from response_pairs import Pair,Display

class ResponseExternalTests(unittest.TestCase):
    def test_channels(self):
        rng=np.random.default_rng(13)
        x=rng.normal(size=(34,7,19))
        np.testing.assert_allclose(signal(x),signal(x+rng.normal(size=(34,7,1))),atol=1.e-13)
        np.testing.assert_allclose(signal(x,nbins=3),signal(x)[:,:48])
        x0=x.copy();x0[:,:,16:]=55
        np.testing.assert_allclose(signal(x0),signal(x))
        x0=x.copy();x0[:,:,:16]=55
        np.testing.assert_allclose(signal(x0,'ocular'),signal(x,'ocular'))
        for i in (3,7):
            q=prior(i)
            self.assertEqual(q.shape,(16*i,));self.assertAlmostEqual(q.sum(),1.)
    def test_assignment(self):
        rng=np.random.default_rng(235)
        x=np.tile(np.arange(5),(5,8))
        for row in x:rng.shuffle(row)
        for k in (2,4,5):
            w,B,M,U=design(x[:k])
            off=rng.normal(size=(k,1))+rng.normal(size=5)[x[:k]]
            ix=len(w)//3
            v=(M@(off.ravel()+B[:,ix]))
            np.testing.assert_allclose(v,U[:,ix],atol=1.e-12)
            s,q=targetscores(x[:k],U,v)
            a=score(s,q,w,w[ix])
            self.assertEqual(a['accuracy'],1.);self.assertEqual(a['rank'],1.)
            self.assertEqual(a['joint'],1.)
            s,q=targetscores(x[:k],U,0*v)
            a=score(s,q,w,w[ix])
            self.assertAlmostEqual(a['accuracy'],.2);self.assertAlmostEqual(a['joint'],1/len(w))
            self.assertAlmostEqual(a['separate'],.2);self.assertEqual(a['rank'],(len(w)+1)/2)
            ids=(w[ix,:,None]+1)*10+x[:k]+1
            np.testing.assert_array_equal(target(dict(letters=x[:k],rows=np.arange(40*k).reshape(k,40)),ids.ravel()),w[ix])
    def test_two_alternatives(self):
        rng=np.random.default_rng(16)
        m=rng.integers(0,2,size=(36,2),dtype=np.uint8)
        a=m[:,0].astype(float)-m[:,1]
        x=rng.normal(size=(36,14));y=rng.normal(size=(36,14))
        w=rng.normal(size=8)
        u=Pair('z',x,y);d=Display(m,None,None,None)
        z=calculate(u,d,w)
        self.assertAlmostEqual(z[-1],a@((x-y)[:,:8]@w))
        z2=calculate(Pair('z',y,x),d,w)
        self.assertAlmostEqual(z[-1],-z2[-1])
        h=outcome(z,0,'a',1,{})
        g=outcome(z2,1,'a',0,{})
        for k in ('correct','separate','aligned','phase_logit'):self.assertAlmostEqual(h[k],g[k])
        m[:,0]=m[:,1]
        self.assertEqual(outcome(calculate(u,d,w),0,'a',1,{})['correct'],.5)
if __name__=='__main__':unittest.main()
