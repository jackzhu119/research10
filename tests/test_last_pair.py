import unittest
import numpy as np
from cursor import reference
from startup_moments import Buffer,location_scale
from last_pair import solve,safe_box
from last_pair_eval import grade

def literal(packets,L,code,interp,unit):
    h=Buffer(L);t=len(packets)-2
    for k,x in enumerate(packets[:t]):h.update(1+((code>>k)&1),x)
    out=[]
    for x in packets[t:]:
        mu,sd=location_scale(h.mean()[1])
        if not sd>0:
            out.append(np.full(len(x),-1.))
        else:out.append(reference(unit*(x-mu)/sd)[int(interp)])
        h.update(1,x)
    return out

class LastPair(unittest.TestCase):
    def test_literal(self):
        rng=np.random.default_rng(42432)
        for t,L,unit in [(5,7,490.),(6,42,50.),(6,11,2.),(7,4,12.)]:
            x=[rng.standard_normal(i) for i in rng.integers(2,12,t+2)]
            for interp in [True,False]:
                allv=[literal(x,L,j,interp,unit) for j in range(1<<t)]
                for truth in [0,5,29]:
                    obs=allv[truth]
                    if not interp:obs=[obs[0],obs[1][:-1]]
                    expected=[sum((1<<k)*np.allclose(u[:len(v)],v,equal_nan=True,atol=1e-6,rtol=0.)
                                   for k,(u,v) in enumerate(zip(row,obs))) for row in allv]
                    for screen in [False,True]:
                        r,status,_=solve(x,obs,L,unit,interp,screen)
                        np.testing.assert_array_equal(expected,status)
                        for k,a in enumerate(grade(truth,t,status[truth],r),1):
                            valid=np.nonzero((status&k)==k)[0]
                            self.assertEqual(a['candidates'],len(valid))
                            force=(1<<t)-1
                            for v in valid:force&=~(int(v)^truth)
                            self.assertEqual(a['correct'],force.bit_count())
    def test_vertices_and_zeros(self):
        x=[np.array([1.,-1.,0.])]*7
        obs=literal(x,4,2,True,1.)
        self.assertTrue(np.isnan(obs[0][-1]))
        self.assertGreaterEqual(solve(x,obs,4,1.,True)[0]['joint'][0],1)
        obs[0][0]+=.03
        self.assertEqual(solve(x,obs,4,1.,True)[0]['joint'][0],0)
        with self.assertRaises(ValueError):solve(x,obs[:1],4,1.,True)
