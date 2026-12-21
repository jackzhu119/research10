import unittest
from collections import defaultdict
import numpy as np
from weight_class import compatible,weights,Class,EMPTY

def literal(n,y,L):
    q=[[],[]];t=0
    for j,i in enumerate(n):
        s=(y>>j)&1
        q[s]=(q[s]+list(range(t,t+i)))[-L:]
        t+=i
    k=sum(bool(a) for a in q);result=[0]*t
    for a in q:
        for i in a if len(a)==L else a[:-1]:result[i]=len(a)*k
    return tuple(result)

class WeightClass(unittest.TestCase):
    def test_all_assignments(self):
        rng=np.random.default_rng(22)
        for n,L in [([1,1],2),([1]*6,3),([5,4,3,12,5,4,1,8],6),([2,3,4,2,3],20)]+[
            (rng.integers(1,7,t+1).tolist(),int(rng.integers(2,15))) for t in range(2,9) for _ in range(7)]:
            group=defaultdict(lambda:EMPTY)
            for y in range(1<<(len(n)-1)):
                p=literal(n[:-1],y,L),literal(n,y,L)
                f,g=weights(n,y,L)
                self.assertEqual((tuple(f),tuple(g)),p)
                group[p]=group[p].absorb(Class(1,y,y))
            for (f,g),truth in group.items():self.assertEqual(compatible(n,L,np.array(f),np.array(g)),truth)
