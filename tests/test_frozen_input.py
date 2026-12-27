import unittest
import numpy as np

from frozen_input import roster, hidden_input, hidden_head, explicit_head, candidates
from waveform_inputs import graph, clock_nodes, average
from paired_waveform import paired_white,reflect
from terminal_observers import density
from common_commands import score
from types import SimpleNamespace


class FrozenInputTest(unittest.TestCase):
    def test_graph_and_routing(self):
        rng=np.random.default_rng(479)
        for k in [4,6,36]:
            dev=k==36
            ids=np.tile(np.arange(12),5) if dev else np.tile(np.arange(k),10)
            t=np.cumsum(rng.integers(50,155,size=len(ids)))
            a,b,p=paired_white(t,409 if dev else 400,16 if dev else 31,k)
            x,n=graph(a,dev)
            np.testing.assert_array_equal(x,clock_nodes(t[p],dev)[0])
            self.assertGreater(n,0)
            self.assertEqual(graph(b,dev)[1],0)
            c=reflect(a,ids[p])
            np.testing.assert_allclose(average(c,ids[p],dev),average(a,ids[p],dev),atol=1.e-12)
            idx=roster(ids[p][None],k)
            gaps=rng.integers(0,145,size=(30,40))
            y=rng.normal(size=gaps.shape)>.4
            lookup=density(gaps,y,np.arange(411))
            np.testing.assert_allclose(hidden_input(x[None],idx,lookup),
                      score(gaps,y,x[None],idx),rtol=0,atol=1.e-12)
            j=np.argsort(p)
            np.testing.assert_allclose(hidden_input(x[None,j],idx[:,j],lookup),
                      hidden_input(x[None],idx,lookup),rtol=0,atol=1.e-12)

    def test_clean_ids(self):
        with self.assertRaises(ValueError):roster(20+np.tile(np.arange(12),5)[None],36)
        with self.assertRaises(ValueError):roster(np.arange(4)[None],4)
        with self.assertRaises(ValueError):roster(np.zeros((1,60),int),36)
        with self.assertRaises(ValueError):roster(np.zeros((1,60),int),5)

    def test_folds_and_null(self):
        q=np.arange(36).reshape(3,12).astype(float)
        z=candidates(q,True)
        self.assertEqual(z.shape,(3,36))
        np.testing.assert_array_equal(z.mean(1),np.zeros(3))
        ids=np.tile(np.arange(12),(3,5))
        nodes=np.tile([1,0],(3,60,1))
        pars=[SimpleNamespace(lookup=np.arange(2),w=np.array([3.,-2.,i+1]))for i in range(3)]
        a=hidden_head(z,nodes,ids,np.arange(3),pars)
        np.testing.assert_array_equal(a,z*np.arange(1,4)[:,None])
        ex=[(np.ones((1,36))*i,1) for i in range(3)]
        np.testing.assert_array_equal(explicit_head(z,np.arange(3),ex),z+np.arange(3)[:,None])


if __name__=='__main__':unittest.main()
