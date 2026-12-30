import unittest
from itertools import combinations
import numpy as np
import reserve_site as arm
from bipolar_choice import choose,refit,evaluate


class Test(unittest.TestCase):
    def test_exhaustion(self):
        gen=np.random.default_rng(728)
        for n in (3,4,7,16,32):
            e=np.array(list(combinations(range(n),2)))
            for i in range(10):
                x=gen.integers(10,size=len(e))/10
                t,ix,q=arm.policy(e,x)
                for a in q.values():self.assertAlmostEqual(a.sum(),1.)
                p=arm.weights(x)
                np.testing.assert_allclose(np.bincount(ix[:,2],weights=q['protected'],minlength=len(p)),p)
                for j in np.flatnonzero(p):
                    b=ix[:,2]==j;u=x[ix[b]]
                    self.assertAlmostEqual((q['protected'][b]@u.min(1))/p[j],max(u.min(1)))
                    self.assertAlmostEqual((q['average'][b]@u.mean(1))/p[j],max(u.mean(1)))
                for r,v in zip(t,ix):
                    for k in range(3):
                        self.assertEqual(set(np.delete(r,k)),set(e[v[k]]))

    def test_spare(self):
        e=np.array(list(combinations(range(5),2)))
        v=np.array([.9,.8,.5,.65,.45,.89,.66,.23,.12,.34])
        t,ix,w=arm.policy(e,v,[.5,.9,.6])
        self.assertEqual(t[w['protected'].argmax(),2],4)
        self.assertEqual(t[w['intact'].argmax(),2],3)
        self.assertEqual(t[w['average'].argmax(),2],3)
        with self.assertRaises(ValueError):arm.policy(e,v[:-1])
        with self.assertRaises(ValueError):arm.policy(e[::-1],v)
        with self.assertRaises(ValueError):arm.policy(e,v,[1,2,3])

    def test_prediction(self):
        rng=np.random.default_rng(27)
        x=rng.normal(size=(180,5,12));y=np.tile([1,0,0,0,0,0],30)
        phase=np.repeat(np.arange(10),18)
        t,idx,q=arm.select(x,y,phase)
        e,m,core=choose(x,y,phase,seed=725)
        np.testing.assert_allclose(q['protected'],arm.select(x,y,phase,compare_intact=False)[2]['protected'])
        h=q['protected'].argmax()
        a=x[:,t[h]]
        model=arm.fit(a,y)
        shift=rng.normal(size=(len(x),1,12))
        np.testing.assert_allclose(arm.predict(a,model),arm.predict(a+shift,model),atol=1e-11)
        for j in range(3):
            keep=np.delete(a,j,axis=1)
            v=evaluate(keep,refit(keep,y))
            b=x[:,e[idx[h,j]]]
            np.testing.assert_allclose(evaluate(b,refit(b,y)),v,atol=1.e-12)
        with self.assertRaises(ValueError):arm.fit(x,y)


if __name__=='__main__':unittest.main()
