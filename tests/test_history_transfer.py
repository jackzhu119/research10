import unittest
from types import SimpleNamespace
import numpy as np
from history_transfer import predecessors,signature,parameters,from_trials,transition,transform
class Tests(unittest.TestCase):
    def test_same_header_many_histories(self):
        a=np.arange(8.)
        b=from_trials(4,[1,2],[a,-a]);c=from_trials(4,[1,2],[a[[7,6,5,4]],-a[4:]])
        np.testing.assert_array_equal(parameters(b),parameters(c))
        ends={j:parameters(s) for j,s in enumerate([b,c])}
        self.assertEqual(predecessors(ends,{9:signature(ends[0])}),{9:[0,1]})
        b.update(1,[99]);c.update(1,[99])
        self.assertFalse(np.array_equal(parameters(b),parameters(c)))
    def test_one_decision(self):
        rng=np.random.default_rng(88)
        y=np.tile([1,2],5)
        a=[rng.normal(size=9) for _ in y];b=[rng.normal(size=9) for _ in y]
        before=SimpleNamespace(command=y)
        m=23;first=parameters(from_trials(m,y,a))
        for keep in [True,False]:
            buf=from_trials(m,y,a) if keep else from_trials(m,[],[])
            pos=[]
            for j,x in enumerate(b):
                par=parameters(buf) if j else first
                pos.append(np.floor(2047.5+np.cumsum(transform(x,par))*(2047.5*.128/3)))
                buf.update(y[j],x)
            record=SimpleNamespace(command=y,positions=pos,edge=np.zeros(len(y)))
            kind,v=transition(before,a,record,b,m,3.,first)
            self.assertEqual(kind,'carry' if keep else 'fresh')
            self.assertTrue(all(r['violations']==0 for r in v if r['chosen']))
            for z in record.positions[2:]:z[:]=2047
            self.assertEqual(kind,transition(before,a,record,b,m,3.,first)[0])
