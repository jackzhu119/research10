from unittest import TestCase
import itertools
import numpy as np
from inverse_simulation import generate
from inverse_projection import score
from joint_search import Joint,unary

class JointUpdates(TestCase):
    def test_simultaneous(self):
        _,_,cases=generate(171,False,blocks=3)
        z=cases['stepped']
        s=Joint(z,2)
        v=np.array([[1,0,0,0,-1,0],[0,0,1,0,0,0]])
        expected=min(score(z,np.stack([a,b])) for a in unary(v[0]) for b in unary(v[1]))
        self.assertAlmostEqual(s.joint(v)[0],expected,places=10)
        d=s.certify(v)
        vals=[]
        for x in itertools.product([-1,0,1],repeat=3):
            if any(x):
                u=np.zeros(6);u[[0,2,4]]=x;vals.append(u)
        optimum=min(score(z,np.stack([a,b])) for a in vals for b in vals)
        self.assertAlmostEqual(d['restricted_optimum'],optimum,places=10)
        w,h=s.solve_joint()
        self.assertTrue(all(cost+1e-10>=score(z,w) for cost,v,j in s.options(w)))
    def test_recomputed_history(self):
        from wide_data import Block
        from joint_evaluation import simulate,planted_case
        rng=np.random.default_rng(884)
        y=np.resize(np.arange(1,5),75)
        n=np.full(75,100)
        a=[rng.normal(size=(100,62))+rng.normal(size=(1,62)) for t in n]
        b=Block(1,1,1,np.repeat([1,2,3],25),n,y,y,None,a)
        for j in [0,8]:
            key,w=planted_case(j)
            t,observed=simulate([b],3,w,key['ref'])
            self.assertGreater(sum(t.design.early),0)
