import unittest
from itertools import combinations,product
from collections import Counter
import numpy as np
from difference_code import residual,directed,classes,hamming_certificate,hamming,prefix_table
from speller_windows import signals,cuts,SCALP
from speller_native import decode

class Difference(unittest.TestCase):
    def test_exhaustive_small(self):
        for v in product(range(2),repeat=6):
            b=np.vstack([np.zeros(3,int),np.reshape(v,(2,3)),np.ones(3,int)])
            g=np.repeat([21,22],2)
            c,n=classes(b,g)
            y=directed(b)
            shortest,at=hamming_certificate(b,g)
            unique=np.unique(c,return_index=True)[1]
            pairs=Counter(hamming(y[i],y[j],g)for i,j in combinations(unique,2))
            self.assertEqual((shortest,at),(min(pairs),pairs[min(pairs)])if pairs else(0,0))
            for i,j in combinations(range(len(y)),2):
                delta=residual(y[i]-y[j],g)
                self.assertEqual(c[i]==c[j],np.allclose(delta,0))
            self.assertTrue(np.all(c.reshape(3,3).diagonal()==c[0]))

    def test_refinement(self):
        rng=np.random.default_rng(283)
        b=rng.integers(0,2,(38,12));g=rng.integers(1,4,38)
        result,m=prefix_table(b,g)
        for v in result:
            j=v['flashes']
            _,s=classes(b[:j],g[:j])
            self.assertEqual(v['classes'],len(s))
            self.assertEqual(v['solved'],int((s==1).sum()))
            self.assertEqual(v['solved'],int(((m>0)&(m<=j)).sum()))
        z=directed(b)
        ids,_=classes(b,g)
        freq=Counter(hamming(z[i],z[j],g)for i,j in combinations(np.unique(ids,return_index=True)[1],2))
        self.assertEqual(hamming_certificate(b,g),(min(freq),freq[min(freq)]))

    def test_windows(self):
        rng=np.random.default_rng(283)
        a=rng.integers(-100,100,(22000,37),dtype='i2')
        t=np.arange(1300,1300+68*250,250)
        for phase in (True,False):
            h,m=signals(a,t,phase)
            self.assertTrue(m.all())
            np.testing.assert_allclose(h[:,:,SCALP].mean(2),0,atol=1e-6)
            lo=50 if phase else -850;u=-100 if phase else -1000
            ref=.1*(a[t[0]+lo:t[0]+lo+100,19].mean()-a[t[0]+u:t[0]+u+100,19].mean())
            self.assertAlmostEqual(h[0,0,19],ref,places=5)
            self.assertEqual(cuts(t,m).sum(axis=1).tolist(),[15,32,68])
        b=a.copy();b[t[17]:]=0
        h,m=signals(a,t,True)
        np.testing.assert_array_equal(h[cuts(t,m)[0]],signals(b,t,True)[0][cuts(t,m)[0]])
        self.assertFalse(signals(b,np.array([2]),True)[1][0])

class Projection(unittest.TestCase):
    def test_likelihood(self):
        from speller_decode import logits,Weights,outcome
        rng=np.random.default_rng(1883)
        for k in [2,4,7]:
            n=19;h=rng.standard_normal(8)
            g=rng.integers(0,3,n)
            b=rng.integers(0,2,(n,k));x=rng.standard_normal((n,8));z=rng.standard_normal((n,8))
            A=rng.standard_normal((8,8));prec=A.T@A+np.eye(8)
            fit=Weights(h,prec@h,h@prec@h,0)
            def score(resid):
                w=residual(resid,g)
                return -.5*np.sum((w@prec)*w)
            for pair in (True,False):
                l=logits(x,z,b,g,fit,pair)
                brute=np.empty((k,k))
                for i,j in product(range(k),repeat=2):
                    r=x-np.outer(b[:,i],h)
                    s=z-np.outer(b[:,j],h)
                    brute[i,j]=score(r-s) if pair else score(r)+score(s)
                np.testing.assert_allclose(l-l[0,0],brute-brute[0,0],atol=1e-9)
                common=rng.standard_normal(x.shape)
                u=rng.normal(size=(3,8))[g];v=rng.normal(size=(3,8))[g]
                if pair:
                    np.testing.assert_allclose(l,logits(x+u+common,z+v+common,b,g,fit,True),atol=1e-9)
                    self.assertTrue((np.diag(l)==0).all())
                    np.testing.assert_allclose(l,logits(z,x,b,g,fit,True).T,atol=1e-9)
            o=outcome(np.zeros((k,k)),0,k-1)
            self.assertAlmostEqual(o['both'],1/k**2)
            self.assertAlmostEqual(o['joint_loss'],2*np.log2(k))

    def test_fit(self):
        from speller_decode import train,logits
        rng=np.random.default_rng(1903)
        H=rng.normal(size=5)
        y=rng.normal(size=200)
        x=np.outer(y,H)+rng.normal(size=(len(y),5))*.05
        fit=train(x,y)
        np.testing.assert_allclose(H,fit.effect,atol=.02)
        B=rng.integers(0,2,(68,16));g=np.repeat([21,22],34)
        first,second=7,12
        nuisance=rng.normal(size=(68,5))*100
        a=np.outer(B[:,first],H)+nuisance
        b=np.outer(B[:,second],H)+nuisance
        score=logits(a,b,B,g,fit,True)
        self.assertEqual(np.unravel_index(score.argmax(),score.shape),(first,second))
        same=logits(a,a,B,g,fit,True)
        self.assertEqual((same==same.max()).sum(),16)
