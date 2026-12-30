import itertools,unittest
import numpy as np
from visit_match import crossed,levels,estimate,weights


class Matching(unittest.TestCase):
    def test_identity_day_and_additive(self):
        n,v=7,3
        i,j,t,s=np.indices((n,n,v,v))
        effect=.15*(i==j)+.05*(i==j)*(t==s)+.06*(t==s)
        table=i+j*.1+t*.2+s*.6+effect
        a=crossed(table)
        for k,answer in [('matched',.20),('other_visit',.15),('extra',.05)]:
            self.assertAlmostEqual(levels(a[k])['effect'],answer)
        self.assertAlmostEqual(levels(a['extra'])['peer'],.06)
        for bad in (np.zeros((7,7,1,1)),np.zeros((2,2,3,2)),np.full((2,2,2,2),np.nan)):
            with self.assertRaises(ValueError):crossed(bad)

    def test_resampling_excludes_self(self):
        n=4
        a=np.random.default_rng(643).normal(size=(n,n))
        draw,assign=weights(n,16,draws=82,permutations=61)
        r=estimate(a,draw,assign)
        e=[]
        for w in draw:
            ids=np.repeat(np.arange(n),w)
            z=np.mean([a[k,k]for k in ids])-np.mean([a[i,j]for i in ids for j in ids if i!=j])
            e.append(z)
        np.testing.assert_allclose([r['lo'],r['hi']],np.quantile(e,[.025,.975]))
        vals=[levels(a[:,p])['effect']for p in assign]
        self.assertEqual(r['p'],(1+sum(abs(z)>=abs(r['effect'])-1.e-13 for z in vals))/62)
        perms=np.array(list(itertools.permutations(range(n))))
        null=np.array([levels(a[:,p])['effect']for p in perms])
        self.assertAlmostEqual(null.mean(),0)
