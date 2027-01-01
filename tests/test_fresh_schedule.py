import itertools,unittest
import numpy as np
from collections import Counter,defaultdict
from cyclic_history import history
from fresh_schedule import fresh


class Fresh(unittest.TestCase):
    def test_exact(self):
        rng=np.random.default_rng(776)
        for n in range(4,8):
            y=np.arange(n)%3
            p=np.eye(3)[y]
            u=rng.integers(0,6,(n,3))
            q=fresh(u,y,p)
            perms=np.stack(list(itertools.permutations(range(n))))
            x=perms[:,:4]
            v=history(p,u[x[:,:3]])['ordered']
            hit=v[np.arange(len(v)),y[x[:,3]]]
            self.assertAlmostEqual(hit.mean(),q['fresh'])
            self.assertAlmostEqual(hit[x[:,3]>=3].mean(),q['conditional'])
            obs=defaultdict(Counter)
            for i,j,k,l in x:obs[y[i],y[j],y[k]][y[l]]+=1
            self.assertAlmostEqual(sum(max(a.values())for a in obs.values())/len(x),q['oracle'])
            self.assertAlmostEqual(q['fresh'],fresh(u,y,np.roll(p,2,0))['fresh'])

    def test_rotation_example(self):
        for n in (4,5,8,12):
            x=np.eye(n)
            c=fresh(x,np.arange(n),x)
            self.assertEqual(c['cyclic_oracle'],1.)
            self.assertAlmostEqual(c['oracle'],1/(n-3))
            self.assertAlmostEqual(c['orientations'],1.)
            self.assertEqual(c['eeg'],1.)

    def test_idx(self):
        with self.assertRaises(ValueError):fresh(np.eye(3),[0,1,2],np.eye(3))
        with self.assertRaises(ValueError):fresh(np.eye(4),[0,4,1,2],np.eye(4))
