import unittest
import numpy as np
from checker_repair import checker,solve,tally,slots,incidence,count_side
from partition_repair import latin,edits


class TestChecker(unittest.TestCase):
    def test_formula(self):
        for n in range(4,18):
            a=checker(n)
            q=tally(a)
            self.assertEqual(q['distinct'],n*n)
            self.assertEqual(q['side_coflashes'],0)
            self.assertEqual(q['minimum_distance'],4)
            self.assertEqual(q['immediate'],2)
            # The boundary repeats are forced by complete pair coverage.
            for j,k in ((0,1),(0,2),(1,2)):
                d=a[j*n:(j+1)*n]@a[k*n:(k+1)*n].T
                np.testing.assert_array_equal(d,np.ones((n,n)))
        with self.assertRaises(ValueError):checker(3)

    def test_hard_prefix(self):
        self.assertIsNone(solve(latin()))
        b=checker()
        self.assertEqual(solve(b).changed,0)
        self.assertEqual(solve(b,True).transitions,0)

    def test_repair(self):
        a=checker(4)
        x,y,z=slots(a)
        v=incidence(np.stack((x,x,z)),4)
        self.assertEqual(tally(v)['distinct'],16)
        u=incidence(np.stack((x,x,x)),4)
        self.assertEqual(tally(u)['distinct'],4)
        # The four keys at time 3 in both previous rounds have to fill
        # all four last slots. If none previously used slot 0 the ban
        # on *new* immediate repeats proves infeasibility.
        self.assertIsNone(solve(u))
        u=incidence(np.stack((x,x,(x+1)%4)),4)
        for flag in (True,False):
            t=solve(u,flag)
            self.assertIsNotNone(t)
            self.assertEqual(t.changed,12)
            self.assertEqual(t.value,t.lower_bound)
            self.assertEqual(tally(t.layout)['side_coflashes'],0)
            self.assertEqual(tally(t.layout)['immediate'],1)
            self.assertEqual(edits(u,t.layout),(t.changed,t.transitions,t.movement))

    def test_swapped_slot(self):
        a=checker()
        x,y,z=slots(a)
        z[[0,1]]=z[[1,0]]
        u=incidence(np.stack((x,y,z)),6)
        self.assertGreater(count_side(u),0)
        self.assertEqual(solve(u).changed,2)


if __name__=='__main__':unittest.main()
