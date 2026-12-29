import numpy as np
import unittest
from neighbor_votes import compare,groups


def cells():
    x=np.arange(36)
    return np.vstack([np.equal.outer(np.arange(6),x//6),np.equal.outer(np.arange(6),x%6)])


class Neighbor(unittest.TestCase):
    def test_matches(self):
        a=cells()
        # Corner 0. One row neighbor and one column neighbor, each with four
        # remote alternatives that share exactly the same target flashes.
        x=np.zeros(12);x[1]=1;x[7]=1
        m,rows=compare(a,x,np.arange(12),0)
        p,=[q for q in rows if q['region']=='side'and q['match']=='exact']
        self.assertEqual(p['pairs'],8)
        self.assertEqual(p['eligible_neighbors'],2)
        self.assertEqual(p['probability'],1.)
        self.assertEqual(m['diagonal_errors'],1.)
        x[[0,6]]+=300
        m,rows=compare(a,x,np.arange(12),0)
        p,=[q for q in rows if q['region']=='side'and q['match']=='exact']
        self.assertEqual(p['probability'],1.)
        self.assertEqual(m['wrong'],0.)

    def test_ties(self):
        s,r=compare(cells(),np.zeros(12),np.arange(12),14)
        self.assertAlmostEqual(s['side_votes'],4/35)
        self.assertAlmostEqual(s['side_errors'],4/36)
        for q in r:
            if q['supported']:self.assertEqual(q['probability'],.5)
        self.assertEqual(sum(groups(6)['side']),3)
        self.assertEqual(sum(groups(6)['diagonal']),2)

    def test_timings(self):
        rng=np.random.default_rng(597)
        t=np.arange(60);x=rng.standard_normal(60)
        a=np.tile(cells(),(5,1))
        i=rng.permutation(60)
        s,r=compare(a,x,t,3)
        u,w=compare(a[i],x[i],t[i],3)
        self.assertEqual(s,u)
        for p,q in zip(r,w):
            for key in ('pairs','probability','eligible_neighbors','incorrect_weight'):
                np.testing.assert_equal(p[key],q[key])
        with self.assertRaises(ValueError):compare(a,x,t*0,3)
        with self.assertRaises(ValueError):compare(a[:-1],x[:-1],t[:-1],3)

    def test_no_support(self):
        # Side neighbors alone share the first target flash.
        g=groups(0)
        a=np.zeros((5,36),int)
        a[0,0]=a[1,0]=1
        a[0,g['side']]=a[2,g['side']]=1
        a[3:,g['remote']|g['diagonal']]=1
        s,r=compare(a,np.arange(5),np.arange(5),0)
        q,=[v for v in r if v['region']=='side'and v['match']=='exact']
        self.assertEqual(q['supported'],0)
        self.assertTrue(np.isnan(q['probability']))
