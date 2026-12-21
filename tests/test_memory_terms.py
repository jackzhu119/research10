import unittest
import numpy as np
from marginal_reference import Pool,raw
from native_signal import Axes,DEFAULT
from memory_terms import moments,displacement

class TestMemoryTerms(unittest.TestCase):
    def test_independent_histories(self):
        rng=np.random.default_rng(125)
        for L in (3,8,23,220):
            for route in ('H','HH','HV'):
                d=len(route)
                y=rng.integers(1,2*d+1,40)
                x=[rng.normal(size=(n,d)) for n in rng.integers(2,13,40)]
                h=Axes(DEFAULT,route,L)
                ph=[Pool(2*L,DEFAULT[:d]) for _ in range(d)]
                ref=[];base=[]
                for k,a in zip(y,x,strict=True):
                    ref.append(raw(h.affine()))
                    base.append(np.stack([ph['HV'.index(c)].moments()[j] for j,c in enumerate(route)]))
                    h.consume(k,a);ph[(k-1)//2].consume(a)
                for j,c in enumerate(route):
                    b,p,t,state,active,swap,ch,e=moments(x,y,j,'HV'.index(c),L,DEFAULT[j])
                    np.testing.assert_allclose(b,np.stack(ref)[:,j],atol=1e-12)
                    np.testing.assert_allclose(p,np.stack(base)[:,j],atol=1e-12)
                    np.testing.assert_allclose(t.sum(1),b-p,atol=1e-12)
                    assert (t[state==4,1:]==0).all() and (t[state==2,0]==0).all()
                    s=np.column_stack((b[:,0],np.sqrt(b[:,1]-b[:,0]**2)))
                    for speed in (54.6,1.e4):
                        r,z,v,_,g=displacement(np.stack([q[0] for q in x])[:,j],speed,b,p,t,s)
                        np.testing.assert_allclose(r,v.sum(1),atol=1.e-9)
                        np.testing.assert_allclose(z,0.,atol=1.e-10)
    def test_fetch(self):
        packets=[np.arange(1.,5.)[:,None],np.arange(5.,11.)[:,None],np.ones((2,1))]
        b,p,t,state,n,c,*_=moments(packets,np.array([1,2,2]),0,0,4,DEFAULT[0])
        self.assertEqual(c[2],2)
        np.testing.assert_allclose(t[2,0],[(1+2-5-6)/8,(1+4-25-36)/8])
        self.assertEqual(state[2],4)
    def test_no_exposure(self):
        a=[np.zeros((3,2))]*4
        b,p,t,state,*_=moments(a,[1,1,1,1],1,1,4,DEFAULT[1])
        np.testing.assert_array_equal(state,np.zeros(4))
        np.testing.assert_array_equal(t,np.zeros_like(t))
