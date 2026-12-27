import unittest
import numpy as np
from types import SimpleNamespace
from typing_effects import matrix,randomization,design
from prompt_pairs import reciprocal_two,aligned


class Prompts(unittest.TestCase):
    def test_swaps(self):
        people=np.repeat(np.arange(4),2)
        y=np.tile([0,1],4)
        items=[SimpleNamespace(signature=j,person=p)for p,j in zip(people,y)]
        r,m,d=matrix(items)
        np.testing.assert_equal(r,(people[:,None]!=people[None,:])&(y[:,None]==y[None,:]))
        self.assertTrue(m.all())
        perm=randomization(people,y,r)
        self.assertEqual(len(perm),16)
        self.assertEqual(perm[0],1)
        self.assertEqual(perm.mean(),.5)
        for i,b in enumerate(items):b.signature=i
        r,m,d=matrix(items)
        self.assertFalse(m.any())
        np.testing.assert_equal(randomization(people,y,r),.5)

    def test_full_pair_metric(self):
        rng=np.random.default_rng(5)
        labels=np.array([[0,1,2],[1,1,3]])
        scores=rng.normal(size=(2,3,4))
        priors=np.eye(4)[labels].mean(0)
        m=aligned(scores,labels,priors)
        self.assertAlmostEqual(m['mass'],2/9)
        self.assertEqual(m['prior_matched'],.5)
        self.assertEqual(m['joint_matched'],m['wave_matched'])
        a=reciprocal_two(scores,labels)[0].sum(1)
        b=reciprocal_two(scores+rng.normal(size=(1,3,4))+rng.normal(size=(2,3,1)),labels)[0].sum(1)
        np.testing.assert_allclose(a,b,atol=1e-12)
        with self.assertRaises(ValueError):reciprocal_two(scores,np.ones_like(labels))

    def test_no_template_match(self):
        ref=np.tile(np.arange(10),(4,1))
        s=np.eye(36)[:10]
        u=design(ref,ref,s)
        np.testing.assert_equal(u['position'],u['roster_position'])
        np.testing.assert_equal(u['wave_roster'],u['wave_position'])

if __name__=='__main__':unittest.main()
