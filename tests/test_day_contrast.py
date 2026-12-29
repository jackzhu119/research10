"""S590. The visit swap statistic must cancel any participant-specific offset."""
import unittest
import numpy as np
from day_contrast import contrast,exact


class Pair(unittest.TestCase):
    def test_small(self):
        a=np.arange(4.)
        self.assertAlmostEqual(exact(a,a),2/24)
        self.assertAlmostEqual(exact(a,np.ones(4)),1.)
        self.assertAlmostEqual(exact(a,a),exact(a,1.5-a))

    def test_within_person(self):
        rng=np.random.default_rng(590)
        a=rng.normal(size=(8,2))
        b=a+.25*rng.normal(size=(8,2))
        stat=contrast(a,b,590,True)
        extra=contrast(a+rng.normal(size=(8,1)),b+rng.normal(size=(8,1)),590,True)
        for k in ('r_delta','raw_cross','common_change','centered_cov','p_assign'):
            self.assertAlmostEqual(stat[k],extra[k])
        self.assertAlmostEqual(stat['raw_cross']-stat['common_change'],stat['centered_cov']*7/8)


if __name__=='__main__':unittest.main()
