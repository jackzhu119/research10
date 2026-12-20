import unittest
import numpy as np
from affine_cells import constraints,solve,compatible,intervals,envelope
from contact import Contact

class AffineCells(unittest.TestCase):
    def test_envelope(self):
        rng=np.random.default_rng(23)
        for low in [True,False]:
            lines=rng.integers(-9,10,(37,2))
            curve=envelope(lines,low)
            for x in np.geomspace(1e-7,1e7,100):
                (_,_,a,b),=[q for q in curve if q[0]<=x<q[1]]
                self.assertAlmostEqual(a+b*x,(max if low else min)(lines@[1,x]))
    def test_geometry(self):
        rng=np.random.default_rng(23)
        regs=[]
        for i in range(40):
            x=rng.normal(0,.3,151)
            y=rng.normal(rng.uniform(-2,2),.7,151)
            m=Contact(2,feedback=1.5);pos=[]
            for vx,vy in zip(x,y):
                u=m.push([vx,(vy-.2)/.41])
                pos.append(m.state[0])
                if u is not None:break
            q=constraints(i,y[:m.tick],pos)
            self.assertEqual(sum(compatible(b,.2,.41) for b in q),1)
            regs.extend(q)
        result=solve(regs)
        self.assertEqual(result['consensus'],40)
        self.assertLess(abs(result['mu']-.2),.02)
        self.assertLess(abs(result['sd']-.41),.02)
    def test_cap(self):
        q=constraints(0,[0]*151,[0]*151)
        self.assertEqual(len(q),1)
        self.assertTrue(compatible(q[0],0,1))
        self.assertEqual(constraints(0,[0],[.30]),[])
        q=constraints(0,[0],[.275])
        self.assertEqual(sum(compatible(b,-32,1) for b in q),1)
        self.assertTrue(list(intervals(q[0])))
