import unittest
import numpy as np
from external_eval import Stream,roster,vote,dispersion
from replay import Replay

class CrossDataset(unittest.TestCase):
    def test_all_references_against_single_mapping(self):
        for axis in ['LR','UD','2D']:
            maps,refs,known=roster(axis)
            rng=np.random.default_rng(106)
            stream=Stream(axis)
            states=[Replay(stream.dim) for k in maps]
            for i in range(36):
                raw=stream.raw(abs(rng.normal(size=(int(rng.integers(1,152)),6))))
                y=1+i%(2*stream.dim)
                if i>=12:
                    z=vote(stream.step(raw).sum(0))
                    for j,s in enumerate(states):
                        pred=s.predict(raw[:,j])
                        for k,t in enumerate(refs):
                            np.testing.assert_array_equal(z[j*len(refs)+k],pred[t])
                for j,s in enumerate(states):s.observe(y,raw[:,j])
                stream.observe(y,raw)
            empty=stream.raw(np.zeros((0,6)))
            self.assertEqual(stream.step(empty).shape,(0,len(refs)*len(maps),stream.dim))
    def test_dispersion(self):
        e=np.array([[3,1,-3],[3,2,-3],[3,3,-3]])
        np.testing.assert_allclose(dispersion(e),[0,(1/3+2/4+1/5)/3,0])
        np.testing.assert_allclose(dispersion(e),dispersion(e[::-1]*np.array([2,5,7])))
if __name__=='__main__':unittest.main()
