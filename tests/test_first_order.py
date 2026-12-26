import sys
import unittest
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'src'),str(root/'audit')]
from first_order import channel
from appliance_windows import windows
from appliance_shuffle import proposal,push


class FirstPosition(unittest.TestCase):
    def test_closed_form(self):
        for k in range(3,7):
            p,T,summary=channel(k,'U')
            self.assertTrue(np.allclose(p,1/k))
            self.assertAlmostEqual(summary['next_top1'],1/(k-1))
            for seq,weights in T.items():
                target=((k-0)/(k*(k-1)),(k-2)/(k*(k-1)))+(1/k,)*(k-2)
                np.testing.assert_allclose(weights[np.array(seq)-1],target)
        with self.assertRaises(ValueError):channel(2,'F')

    def test_propagation_direct(self):
        # Independently enumerate all triples with nonuniform first proposal.
        q=proposal(4,'F')
        z=list(q)
        a=np.zeros((4,len(q),len(q)))
        for x in z:
            for i,y in enumerate(z):
                for j,v in enumerate(z):
                    a[x[0]-1,i,j]+=q[x]*push(q,x[-1])[y]*push(q,y[-1])[v]
        p,r,_=channel(4,'F')
        for i,y in enumerate(z):
            np.testing.assert_allclose(a[:,i,:].sum(1)/a[:,i,:].sum(),r[y])
        np.testing.assert_allclose(a.sum(1),p[:,None]*a.sum((0,1)),atol=1.e-14)
        self.assertGreater(np.abs(a.sum(2)-p[:,None]*a.sum((0,2))).max(),.001)

    def test_exact_bin_edges(self):
        a=np.arange(2000)[:,None]*np.arange(1,4)
        w=windows(a,[250,500,1400])
        self.assertEqual(w.shape,(3,30,3))
        self.assertTrue(np.array_equal(w[2],np.arange(30)[:,None]*25*np.arange(1,4)))
        with self.assertRaises(AssertionError):windows(a,[1501])
