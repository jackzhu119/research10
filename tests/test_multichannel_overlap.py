import numpy as np
import unittest
from waveform_overlap import compatible
from multichannel_overlap import consensus,flat_intersections


class Sensors(unittest.TestCase):
    def test_intersection(self):
        rng=np.random.default_rng(527)
        for k in range(64):
            x=rng.normal(size=(49,4))[rng.permutation(32)[:15,None]+np.arange(16)]
            x=(x-x[:,:4].mean(1,keepdims=True)).astype('float32')
            x[:rng.integers(14),:,k%4]=0
            if k%7==0:x[:4]=0
            expect=set.intersection(*(set(map(tuple,compatible(w)))for w in x.transpose(2,0,1)))
            self.assertEqual(set(map(tuple,consensus(x))),expect)
            self.assertEqual(set(map(tuple,consensus(x[:,:,::-1]))),expect)

    def test_flat(self):
        x=np.tile(np.arange(8,dtype=np.float32),(4,1))
        x[0,3:]=10;x[1,:5]=1
        e=np.array([[0,1,3],[0,1,4],[0,1,2],[1,2,2],[2,3,2]])
        self.assertEqual(flat_intersections(x,e),2)
        self.assertEqual(flat_intersections(x,np.empty((0,3),int)),0)
