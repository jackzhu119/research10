import unittest
import itertools
import numpy as np
from choice_ladder import targets,credit,choice_path,winners,lexicographic


class Ladder(unittest.TestCase):
    def test_all_ties(self):
        # Enumerate all tie orders in every ternary ranking of a four-way cycle.
        x=np.array(list(itertools.product(range(3),repeat=4)))[:,None,:]
        y=np.broadcast_to([1,0,1,0],x.shape)
        a=targets(x,y)
        for i,s in enumerate(x[:,0]):
            rows=[q[:2]for q in itertools.permutations(range(4))if np.all(np.diff(s[list(q)])<=0)]
            hits=np.array([int(0 in z)+int(2 in z)for z in rows])
            auc=np.mean([.5*(1+np.sign(s[j]-s[k]))for j in (0,2)for k in (1,3)])
            self.assertAlmostEqual(auc,a['cycle_auc'][i,0])
            self.assertAlmostEqual(np.mean(hits)/2,a['target_recall'][i,0])
            self.assertAlmostEqual(np.mean(hits==2),a['exact_set'][i,0])

    def test_alias(self):
        a=np.tile(np.array([[1,0,1],[0,1,0]]),(1,3,1))
        s=np.array([[2**55,0.,1.,0.,-2**55,0.]])
        out=choice_path(a,s,2)
        np.testing.assert_array_equal(credit(out,np.array([2])),[[.5,.5,.5]])
        z=choice_path(a,s,2,[[False,True,False]])
        self.assertTrue(z[0,:,1].all())
        self.assertFalse(z[0,:,0].any())
        np.testing.assert_array_equal(winners(s.reshape(1,2,3),[[0,1,0]]),z[:,:2])

    def test_lex(self):
        x=np.array([1,2,0,2,2,1,0]);y=np.array([1,2,1,0,0,1,0])
        m=lexicographic(x,y)
        for i,j in itertools.product(range(len(x)),repeat=2):
            self.assertEqual(m[i]<m[j],(x[i],y[i])<(x[j],y[j]))
            self.assertEqual(m[i]==m[j],(x[i],y[i])==(x[j],y[j]))

    def test_invalid(self):
        for y in [np.ones((2,1,4)),np.array([[[0,1,1,0]],[[0,1,1,1]]]),np.zeros((1,4))]:
            with self.assertRaises(ValueError):targets(y,y)
        with self.assertRaises(ValueError):credit(np.zeros((2,1,2),bool),[0,0])
        with self.assertRaises(ValueError):lexicographic([1],[np.inf])
        with self.assertRaises(ValueError):choice_path(np.ones((2,3,3)),np.ones((2,3)),3)
