import unittest
import numpy as np
from timing_crossover import rectangles,allocate,exclude


class TimeMatch(unittest.TestCase):
    def test_order(self):
        for R in (8,10,15):
            u=rectangles(R)
            for a,c,b,d in u:
                self.assertIn((c,a,d,b),u)
                self.assertEqual(abs(a-c),R//2)
                self.assertEqual(abs(a-b),2)
                self.assertEqual(a-c,b-d)
                self.assertGreaterEqual(min(np.diff(sorted([a,b,c,d]))),2)

    def test_raw(self):
        t=np.array([1,2,3,5,10,3,2,8])
        r=np.array([1,1,1,1,1,2,2,2])
        u=[1,7]
        for w in range(1,6):
            np.testing.assert_array_equal(exclude(r,t,u,w),
                     [any(abs(t[i]-t[j])<w and r[i]==r[j]for j in u)for i in range(len(t))])

    def test_mask(self):
        rng=np.random.default_rng(692)
        for n,k,R in [(12,2,8),(36,1,15)]:
            code=np.stack([rng.permutation(n)for _ in range(R*6)]).ravel()
            y=(code<k).astype(int)
            r=dict(n=n,k=k,R=R,y=y,code=code,tick=np.arange(len(y)),run=np.repeat([1,2],len(y)//2),width=4)
            with self.assertRaisesRegex(ValueError,'touches'):allocate(dict(r,tick=r['tick']%(n*R),width=n),692)
            r['tick']+=np.arange(len(y))//(n*R)*4
            a,t,v,j=allocate(r,692)
            self.assertEqual(t.shape,(2,6,n//2))
            self.assertEqual(v.shape,(4,6,n//2))
            self.assertTrue((code[t]==code[t[0]]).all())
            self.assertTrue((code[v]==code[v[0]]).all())
            self.assertTrue((y[t].sum(2)==1).all())
            self.assertFalse(np.intersect1d(t,v).size)
            for b,p in enumerate(t):
                for i,w in enumerate(v):
                    if i!=b:self.assertFalse(exclude(r['run'],r['tick'],w,4)[p].any())


if __name__=='__main__':unittest.main()
