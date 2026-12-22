import unittest,itertools
import numpy as np
from cmt_edf import mandatory,tal
class Match(unittest.TestCase):
    def test_all(self):
        words=[w for n in range(5)for w in itertools.product([0,1],repeat=n)]
        for a,b in itertools.product(words,repeat=2):
            r,n=mandatory(a,b);best=None
            for k in range(min(len(a),len(b)),-1,-1):
                f=[set(zip(i,j))for i in itertools.combinations(range(len(a)),k)for j in itertools.combinations(range(len(b)),k)
                         if all(a[x]==b[y]for x,y in zip(i,j))]
                if f:
                    best=set.intersection(*f);break
            self.assertEqual(k,n);self.assertEqual(best,{(i,j)for i,j in enumerate(r)if j>=0})
    def test_tal(self):
        first=b'+0.010\x14\x14\x00+0.012\x148Bit 15\x14\x00'
        second=b'+0.260\x14\x148Bit 24\x14\x00'
        v=tal([np.frombuffer(z,dtype='u1')for z in (first,second)])
        self.assertAlmostEqual(v[0][0],.002);self.assertEqual(v[0][1],'8Bit 15');self.assertEqual(v[1],(.25,'8Bit 24'))
