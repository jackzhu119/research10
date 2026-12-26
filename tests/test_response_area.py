from pathlib import Path
import sys,unittest
import numpy as np
from itertools import combinations,product
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from replicate_budget import survey,color
from response_area import area,exterior,rank_prediction,label_area
from gain_orientation import residual,fifth

class Moments(unittest.TestCase):
    def test_spaces(self):
        self.assertEqual(survey(5,3,3)['missing'],4)
        self.assertEqual(survey(5,4,3)['missing'],0)
        self.assertEqual(survey(4,4,2)['missing'],0)
    def test_schedule(self):
        z=(0,0,1,1,1,3);q=(5,5,5,6,6,6)
        r=color(z,q,3)
        self.assertEqual(len(set(zip(z,r))),6)
        self.assertEqual(len(set(zip(q,r))),6)
    def test_uncertainty(self):
        rng=np.random.default_rng(305)
        for t,k in [(3,6),(21,6),(4,3),(5,15)]:
            y=rng.integers(k,size=t);a=rng.uniform(.1,10,t)
            z=residual(a[:,None]*np.eye(k)[y])
            b=area(z);h=fifth(z)
            self.assertLessEqual(h,3*a.max()*b+1.e-10)
            self.assertGreaterEqual(h,2*a.min()*b-1.e-10)
            self.assertEqual(np.linalg.matrix_rank(z,tol=1.e-11),rank_prediction(y,a,k))
            r=sum(label_area(y[list(s)],a[list(s)],k)for s in combinations(range(t),3))
            self.assertAlmostEqual(r/t**3,b,places=9)
    def test_minor(self):
        rng=np.random.default_rng(25)
        a,b=rng.normal(size=(2,7,4))
        v=exterior(a,b,4)
        for j in range(1,5):
            total=sum(np.linalg.det(a[np.ix_(u,w)])*np.linalg.det(b[np.ix_(u,w)])
                      for u in combinations(range(7),j) for w in combinations(range(4),j))
            self.assertAlmostEqual(v[j],total/7**j,places=12)
        self.assertAlmostEqual(area(a,b),v[2],places=12)
if __name__=='__main__':unittest.main()
