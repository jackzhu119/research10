import unittest
import numpy as np
from count_selection import compare,credit
from count_ledger import Ledger


class Matched(unittest.TestCase):
    def test_invariance(self):
        rng=np.random.default_rng(716)
        n,k=12,2
        c=np.repeat(np.arange(50),n)
        y=np.tile([1]*k+[0]*(n-k),50)
        f=rng.integers(5,size=len(y))
        d=Ledger(y,f,c,n,k)
        x=rng.integers(10,size=len(y))
        u=x+100*d.q
        result=compare(y,f,c,n,k,x,u)
        self.assertGreater(result['ordinary']['second_weight'],.5)
        self.assertGreater(result['ordinary']['auc'][1],.75)
        for key in ['matched','estimate']:
            self.assertEqual(result[key]['second_weight'],.5)
        self.assertEqual(result['support'],'supported')
        a=compare(y,f,c,n,k,y,1-y)
        for k in ['ordinary','omit','matched','estimate']:
            self.assertEqual(a[k]['auc'],[1.,0.])
            self.assertEqual(a[k]['second_weight'],0.)
        with self.assertRaises(ValueError):compare(y,f,c,n,2,x,u[:-1])
        u[0]=np.inf
        with self.assertRaises(ValueError):compare(y,f,c,n,2,x,u)

    def test_no_support(self):
        # Exactly one whole repetition per fold. Only within-cycle pairs exist.
        c=np.repeat([0,1],6);y=np.tile([1,0,0,0,0,0],2)
        a=compare(y,c,c,6,1,y,1-y)
        self.assertEqual(a['between_pairs'],0)
        self.assertIsNone(a['estimate']['second_weight'])
        self.assertEqual(a['estimate']['auc'],[None,None])
        self.assertEqual(credit([1,1+1.e-13]),.5)
        with self.assertRaises(ValueError):compare(y,y,c,6,1,y,1-y)

    def test_all_forced(self):
        c=np.repeat([0,1],4)
        y=np.tile([1,0,0,0],2)
        f=np.array([0,1,1,1,1,0,0,0])
        a=compare(y,f,c,4,1,y,1-y)
        self.assertEqual(a['forced'],8)
        self.assertIsNone(a['matched']['second_weight'])
        self.assertEqual(a['ordinary']['second_weight'],0.)


if __name__=='__main__':unittest.main()
