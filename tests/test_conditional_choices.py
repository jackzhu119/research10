"""Exact finite comparisons on synthetic decisions with all tie patterns."""
import itertools,unittest,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from conditional_choices import check,votes,demo,evaluate,groups,gaps_key

class ExchangeTests(unittest.TestCase):
    def test_bound_exact(self):
        rng=np.random.default_rng(453)
        for n in range(2,8):
            k=4
            y=rng.integers(0,k,n)
            S=rng.integers(0,k,(n,k))
            a=check(S,y)
            q=votes(S)
            baseline=np.mean([np.mean(q[np.arange(n),np.array(r)])for r in itertools.permutations(y)])
            self.assertAlmostEqual(a['exchange'],baseline)
            self.assertAlmostEqual(a['excess'],np.mean(q[np.arange(n),y])-baseline)
            self.assertLessEqual(abs(a['excess']),a['span']+1.e-12)
            if a['fraction']is not None:
                moved=np.mean([q[i,y[i]]-q[i,y[j]]for i,j in itertools.product(range(n),repeat=2)if y[i]!=y[j]])
                self.assertAlmostEqual(a['fraction'],moved)
    def test_extreme_and_degenerate(self):
        x=demo()
        self.assertEqual(x['aliased']['hit'],1)
        self.assertEqual(x['aliased']['excess'],0)
        self.assertIsNone(x['aliased']['fraction'])
        self.assertEqual(x['crossed_order_only']['fraction'],0)
        self.assertEqual(x['crossed_correct']['fraction'],1)
        y=np.array([0,0,0,1,1])
        self.assertAlmostEqual(check(np.eye(2)[1-y],y)['fraction'],-1.)
    def test_conditional_cancellation(self):
        rng=np.random.default_rng(321)
        n=500;k=6;s=rng.integers(0,18,n);p=rng.integers(0,3,n)
        y=rng.integers(0,k,n)
        extra=rng.normal(size=(18,3,k))[s,p]
        value=rng.normal(size=(n,k))
        self.assertEqual(check(extra,y,s,p)['excess'],0)
        a=check(value,y,s,p)
        b=check(value+extra,y,s,p)
        self.assertAlmostEqual(a['linear_contrast'],b['linear_contrast'])
        self.assertEqual(check(value,y,s,p,np.arange(n))['varying'],0)
        self.assertTrue(check(value,y,s,p)['varying']>0)
    def test_time(self):
        t=np.array([[0,21,40],[3,24,43],[4,24,43],[4,25,43]],int)
        v=gaps_key(t)
        self.assertEqual(v[0],v[1])
        self.assertEqual(len(np.unique(v)),3)
        y=np.array([0,0,1,2])
        z=evaluate(np.eye(3)[y],y,np.zeros(4,int),np.ones(4,int),t)
        self.assertEqual(z['schedule']['status'],'all_labels_observed')
        self.assertEqual(z['schedule_and_gaps']['status'],'no_within_key_label_variation')
    def test_no_pooled_subjects(self):
        y=np.repeat(np.arange(3),4)
        z=evaluate(np.eye(3)[y],y,np.zeros(len(y),int),y)
        self.assertEqual(z['schedule']['varying'],0)
        self.assertEqual(z['schedule']['excess'],0)
        self.assertEqual(z['schedule']['people_with_support'],0)
    def test_malformed(self):
        z=np.eye(3)
        for y in [[1,2,3],[-1,1,1],[.2,.3,.4],[0,1]]:
            self.assertRaises(ValueError,check,z,y)
        for j in [np.zeros((4,5),int),np.ones((3,3)),np.array([[0,2,-1]])]:
            self.assertRaises(ValueError,gaps_key,j)
        self.assertRaises(ValueError,check,z,np.arange(3),['','','x'])
        self.assertRaises(ValueError,check,z*np.nan,np.arange(3))
        self.assertRaises(ValueError,check,z*3,np.arange(3),is_vote=True)

if __name__=='__main__':unittest.main()
