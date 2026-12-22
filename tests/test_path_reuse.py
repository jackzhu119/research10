import numpy as np
import unittest
from path_reuse import fragments,compare

class Reuse(unittest.TestCase):
    def test_minimal(self):
        rng=np.random.default_rng(185)
        for n in range(1,17):
            for m in range(1,10):
                v=rng.integers(0,2,(m+1,n));a=v[0];b=v[1:]
                z=[0]
                for last in range(1,n+1):
                    z.append(1+min(z[i] for i in range(last)
                        if i==last-1 or np.any(np.all(b[:,i:last]==a[i:last],1))))
                q,_=fragments(a,b)
                self.assertEqual(q['pieces'],z[-1])
    def test_signs(self):
        records=[(i,1,1,'X',np.array([1,-1])) for i in range(4)]
        bank={('run','same',2):records}
        _,_,v=compare(bank,'run','same','same',np.random.default_rng(185))
        self.assertEqual(v['p'],.125)
        self.assertEqual(v['accuracy'],1)
