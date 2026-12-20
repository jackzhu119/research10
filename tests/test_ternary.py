from unittest import TestCase
from itertools import product
import numpy as np
from inverse_simulation import generate
from inverse_projection import score
from ternary import edits,apply_edit,Search,solve,continuous

class Discrete(TestCase):
    def test_edits_exhaustive(self):
        possible=list(product([-1,0,1],repeat=4))
        for u in possible:
            v=np.array(u)
            found=[tuple(apply_edit(v,q)) for q in edits(v)]
            self.assertEqual(len(set(found)),len(found))
            expect={p for p in possible if 1<=np.sum(v!=p)<=2 and any(p)}
            self.assertEqual(set(found),expect)
    def test_native_objective(self):
        w,y,cases=generate(41,False,blocks=3)
        data=cases['stepped']
        s=Search(data,2)
        init=np.array([[1,-1,0,0,1,0],[0,0,1,-1,0,1]])
        for k in range(2):
            moves,scores=s.neighbors(init,k)
            for m,r in zip(moves,scores):
                g=init.copy()
                g[k]=apply_edit(init[k],m)
                self.assertAlmostEqual(score(data,g),r,places=11)
        a,trace=solve(data)
        for k in range(2):
            self.assertGreaterEqual(s.neighbors(a,k)[1].min()+1e-10,score(data,a))
        for bit in (True,False):
            r,info=continuous(data,a,bit)
            self.assertLessEqual(score(data,r),score(data,a)+1e-10)
            if bit:np.testing.assert_array_equal(r[a==0],0)
        p=np.array([5,2,4,1,0,3])
        other=data.transform(np.eye(6)[:,p]);b,_=solve(other)
        self.assertAlmostEqual(score(data,a),score(other,b),places=11)
