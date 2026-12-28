import unittest
from itertools import permutations
import numpy as np
from waveform_overlap import compatible
from certified_order import fast_compatible,certificate


class Certify(unittest.TestCase):
    def test_exhaustive(self):
        rng=np.random.default_rng(571)
        checks=0
        for z in range(100):
            a=rng.integers(1,100,size=(6,6))
            np.fill_diagonal(a,0)
            if z%2==0:
                u=rng.permutation(6)
                a[u[[0,1,3,4]],u[[1,2,4,5]]]=1
                a[a>1]+=2
            e=np.column_stack((*a.nonzero(),a[a>0]))
            v=certificate(6,e,2,3)
            if v['status']!='certified':continue
            visits=[]
            for i in permutations(range(6)):
                if i[0]<i[3]:
                    visits.append((sum(a[i[j],i[j+1]] for j in [0,1,3,4]),i))
            r=sorted(visits)
            self.assertLess(r[0][0],r[1][0]);self.assertEqual(r[0][0],v['cost'])
            recovered=tuple(np.lexsort((v['time'],v['group'])))
            self.assertEqual(recovered,r[0][1])
            checks+=1
        self.assertGreater(checks,30)

    def test_abstain(self):
        e=np.array([[1,0,3],[0,2,2]])
        self.assertEqual(certificate(3,e,1,width=10)['status'],'missing_intersection')
        self.assertEqual(certificate(3,e,1,width=8)['status'],'certified')
        self.assertEqual(certificate(3,e[:1],1)['status'],'not_enough_links')
        self.assertEqual(certificate(3,np.vstack([e,[1,2,3]]),1)['status'],'tied_boundary')
        self.assertEqual(certificate(3,np.array([[1,0,1],[0,1,1]]),1)['status'],'cycle')

    def test_match(self):
        rng=np.random.default_rng(7541)
        for n in (2,4,16,65,91):
            for duration in (5,24,100):
                for mode in range(3):
                    src=rng.normal(size=n*duration)
                    if mode==1:src=src.round(0)
                    if mode==2:src*=10**rng.uniform(-25,25)
                    t=rng.integers(len(src)-duration,size=n)
                    a=src[t[:,None]+np.arange(duration)]
                    x=(a-a[:,:3].mean(1,keepdims=True)).astype('f4')
                    self.assertEqual(set(map(tuple,compatible(x))),set(map(tuple,fast_compatible(x))))
