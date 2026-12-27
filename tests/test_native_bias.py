import unittest
import numpy as np
from native_pair_bias import one_fold,split
from verify_native_bias import pairs
from pair_exclusion import overlap


class NativeBias(unittest.TestCase):
    def test_hide_every_test_role(self):
        g=np.random.default_rng(411)
        n=46
        edge=overlap(np.arange(n),3)
        e=np.stack(np.nonzero(np.triu(edge,1)),1)
        y=g.random(n)<.4
        part=g.integers(5,size=n)
        for f,held,train in split(part,e,'event'):
            q=y.copy();q[held]^=True
            a,b=one_fold(y,train,held,e)
            c,d=one_fold(q,train,held,e)
            np.testing.assert_array_equal(a,c)
            np.testing.assert_array_equal(a[:,0],~(edge[held][:,train]@y[train]))
            self.assertEqual(b,d)
        for f,held,train in split(part,e,'purged'):
            self.assertFalse(edge[train][:,held].any())
            self.assertTrue(one_fold(y,train,held,e)[0].all())

    def test_pair_weight(self):
        rng=np.random.default_rng(702)
        y=rng.random(71)<.3
        fold=rng.integers(5,size=len(y));group=rng.integers(7,size=len(y))
        z=rng.integers(4,size=(len(y),5))
        s,c=pairs(y,fold,group,z)
        for k in [0,1]:
            A=[(i,j)for i in np.where(y)[0]for j in np.where(~y)[0]if fold[i]==fold[j]and(k==0 or group[i]==group[j])]
            self.assertEqual(c[k],len(A))
            np.testing.assert_allclose(s[k],np.mean([(z[u]>z[v])+.5*(z[u]==z[v])for u,v in A],0))
