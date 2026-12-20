import unittest
import numpy as np
from state_graph import Stream,Hypothesis,advance,graph,times,allowed,decide
from history_transfer import signature
class Tests(unittest.TestCase):
    def test_time_decision(self):
        v=np.array([[1,1,0,0],[1,1,1,1]],bool)
        self.assertEqual(decide(['a','b'],v),(3,'b','b'))
        self.assertEqual(decide(['a','b','b'],v[[0,1,1]]),(3,'b','b'))
        v[1,-1]=False
        self.assertEqual(decide(['a','b'],v),(3,'b','neither'))
        self.assertEqual(allowed(np.array([47,2,-1]),np.array([47,3,2]),True).tolist(),[True,False,True])
    def test_two_transitions(self):
        rng=np.random.default_rng(89)
        def record(n,p):
            return Stream(15,3.,np.array(p),np.array([1,2]),[rng.normal(size=n),rng.normal(size=n)])
        root=record(21,[0,0])
        v,m=advance(root,Hypothesis(('z',),'cold',()))
        mid=record(5,signature(v))
        last=record(12,signature(advance(mid,Hypothesis(('z','b'),'carry',m))[0]))
        data={'b':mid,'a':last,'z':root}
        g=graph(data)
        self.assertEqual(len(g['z']),1);self.assertEqual(len(g['b']),2)
        self.assertEqual(len(g['a']),2);self.assertEqual(g['a'][0].path,('z','b','a'))
        root.truncated=True
        self.assertFalse(graph(data)['a'])
        a=times(last,g['a'][0])
        last.command[-1]=1
        for x,y in zip(a,times(last,g['a'][0]),strict=True):np.testing.assert_array_equal(x,y)
