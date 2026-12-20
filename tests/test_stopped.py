from itertools import product
from unittest import TestCase
import numpy as np
from stopped_path import increments,PAIR,CUTS

class StoppedPositions(TestCase):
    def test_sharp_coordinate_bounds(self):
        for n in [1,4,25,38,65,151]:
            idx=np.minimum(CUTS,n)
            unique,inv=np.unique(idx,return_inverse=True)
            source=np.linspace(-.5,.5,len(unique));source[1::2]=np.nan
            source[-1]=np.nan
            center,radius,complete=increments(source[inv],idx)
            scores=[]
            for signs in product([-1,1],repeat=sum(np.isnan(source))):
                v=source.copy();v[np.isnan(v)]=signs
                v=v[inv];scores.append(v[PAIR[:,1]]-v[PAIR[:,0]])
            np.testing.assert_allclose(np.min(scores,0),center-radius)
            np.testing.assert_allclose(np.max(scores,0),center+radius)
            np.testing.assert_array_equal(complete,radius==0)
            if n<=25:
                self.assertEqual(center[-1],0)
                self.assertEqual(radius[-1],0)
