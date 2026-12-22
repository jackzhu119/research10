from collections import defaultdict
import unittest
from itertools import permutations,product
from assignment_checks import exact,cases
from assignment_evidence import *
from replay_permanent import sweep

def direct(p,x,m):
    h=np.array(sorted(set(permutations(np.repeat(np.arange(len(m)),m)))))
    w=p[np.arange(len(p)),h].prod(-1)
    g=x[np.arange(len(x)),h].prod(-1)
    return ((w/w.sum())@g)/g.mean()

class OrderE(unittest.TestCase):
    def test_rational(self):
        for m,a,w in cases():
            y,r,s,t=exact(m,a,w)
            z=categorical(m,np.repeat([a],len(y),axis=0),np.array(y),w)
            for k,v in [('naive',r),('finite',s)]:
                truth=[[float(v[z[:j]])for j in range(len(z)+1)]for z in y]
                np.testing.assert_allclose(np.exp(z[k]),truth,rtol=1.e-12,atol=1.e-12)
            if sum(m)==2:self.assertGreater(t.naive_stop.max(),1.)
            np.testing.assert_allclose(z['wide'][:,[0,-1]],z['naive'][:,[0,-1]],atol=1.e-13)
    def test_generator_cone(self):
        m=(1,2,1)
        g=np.random.default_rng(275)
        a=g.uniform(.1,2,(4,3))
        v=g.uniform(.1,1,(3,3));x=g.uniform(0,1,(4,3))@v.T
        z=monitor(m,a[None],x[None],rays=v)
        for t in range(5):
            def allmeans(rays):
                d=defaultdict(list)
                for i in product(range(3),repeat=4-t):
                    full=np.vstack([x[:t],rays.T[list(i)]])
                    d[tuple(sorted(i))].append(direct(a,full,m))
                return [np.mean(u)for u in d.values()]
            self.assertAlmostEqual(np.exp(z['finite'][0,t]),min(allmeans(v)),places=11)
            b=np.exp(z['wide'][0,t])
            self.assertAlmostEqual(b,min(allmeans(np.eye(3)+1.e-13)),places=9)
            self.assertLessEqual(b,min(allmeans(v@g.uniform(0,1,(3,3))))+1.e-12)
    def test_prediction(self):
        g=np.random.default_rng(278)
        for m in [(2,1,2),(1,)*7,(4,)*4]:
            a=g.lognormal(size=(2,sum(m),len(m)));x=g.uniform(size=a.shape)
            z=monitor(m,a,x)
            cols=np.repeat(np.arange(len(m)),m)
            for k,base in [('p',a),('q',np.ones_like(a))]:
                h,l=sweep(base[:,:,cols],x[:,:,cols])
                np.testing.assert_allclose(h@np.eye(len(m))[cols],z[k],atol=1.e-12)
            for t in range(sum(m)+1):
                v=x.copy();v[:,t:]=g.random(v[:,t:].shape)
                b=monitor(m,a,v)
                np.testing.assert_array_equal(z['wide'][:,:t+1],b['wide'][:,:t+1])
    def test_empty_and_structural(self):
        z=np.eye(4)[None]
        a=monitor((1,)*4,z,z+.05)
        self.assertTrue(np.isneginf(a['wide'][0,1]))
        self.assertGreater(a['wide'][0,-1],0)
        with self.assertRaises(ValueError):monitor((1,)*4,z,z)
        with self.assertRaises(ValueError):monitor((1,)*4,z[:,:3],z)
        with self.assertRaises(ValueError):categorical((1,)*4,z,np.array([[4,1,0,3]]),z[0]+1)
