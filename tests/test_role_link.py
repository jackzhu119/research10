import unittest
import numpy as np
from role_link import addresses,exposed,crossfit,same_pairs

K=np.arange(36)
M=np.vstack([K[None]//6==np.arange(6)[:,None],K[None]%6==np.arange(6)[:,None]])


class Link(unittest.TestCase):
    def setUp(self):
        a=np.tile(M,(7,1))
        true=np.array([1,8,13,23,5,30,11])
        y=M[:,true].T.ravel()
        n=len(y)
        rng=np.random.default_rng(637)
        perm=rng.permutation(n)
        self.arr=a[perm],y[perm],np.repeat(np.arange(7),12)[perm],np.tile(np.arange(12),7)[perm],rng.permutation(n)%5

    def test_hidden_bits(self):
        a,y,g,t,f=self.arr
        groups=addresses(g,t,a,12,True)
        result=crossfit(a,groups,f,lambda ix:y[ix])
        ok=result['code']>=0
        np.testing.assert_array_equal(result['code'][ok],y[ok])
        for h in range(5):
            hidden=f==h
            other=np.logical_xor(y,hidden)
            one=exposed(a,groups,hidden,other[~hidden])
            two=exposed(a,groups,hidden,y[~hidden])
            for k in one:
                np.testing.assert_array_equal(one[k],two[k])
                np.testing.assert_array_equal(one[k],result[k][hidden])
            with self.assertRaises(ValueError):exposed(a,groups,hidden,other)

    def test_block(self):
        a,y,g,t,_=self.arr
        f=g%5
        r=crossfit(a,addresses(g,t,a,12,True),f,lambda ix:y[ix])
        for k in ('quota','code','same'):self.assertTrue((r[k]==-1).all())
        self.assertTrue((r['size']==36).all())
        self.assertEqual(addresses(g,t,a,12,False),[])
        self.assertEqual(addresses(g,np.zeros_like(t),a,12,True),[])

    def test_pairs(self):
        a,y,g,t,f=self.arr
        idx=np.lexsort((t,g))
        v=(y[idx].reshape(-1,12)).astype('i1')
        h=f[idx].reshape(v.shape)
        obs=same_pairs(1-v,v,h,v)
        self.assertTrue(obs['pairs'].sum()>0)
        np.testing.assert_array_equal(obs['joint_hits'],obs['pairs'])
        np.testing.assert_array_equal(obs['eeg_hits'],0)
        np.testing.assert_array_equal(obs['repaired'],obs['pairs'])
        null=same_pairs(1-v,v,h,np.full_like(v,-1))
        np.testing.assert_array_equal(null['joint_hits'],null['eeg_hits'])
        np.testing.assert_array_equal(null['forced_hits'],.5*null['pairs'])

    def test_shuffled_row_column(self):
        t=np.arange(180)
        rng=np.random.default_rng(624)
        a=np.concatenate([M[rng.permutation(12)]for _ in range(15)])
        y=a[:,21]
        g=addresses(t*0,t,a,180,True)
        self.assertEqual(len(g),1)
        np.testing.assert_array_equal(a[g[0]],np.tile(M,(15,1)))
        q=crossfit(a,g,t%5,lambda ix:y[ix])
        for h in ('quota','code','same'):
            ok=q[h]>=0
            self.assertTrue(ok.any())
            np.testing.assert_array_equal(q[h][ok],y[ok])

    def test_repeats(self):
        a=np.tile(M,(3,1))
        y=a[:,26]
        held=np.arange(36)>=12
        r=exposed(a,[np.arange(36)],held,y[~held])
        for k in ('code','same'):np.testing.assert_array_equal(r[k],y[held])
        self.assertTrue((r['size']==1).all())
        self.assertTrue((r['quota']==-1).all())
        b=np.zeros(len(y),bool)
        r=exposed(a,[np.arange(36)],held,b[~held])
        self.assertTrue(r['contradictory'].all())
        self.assertTrue((r['code']==-1).all())


if __name__=='__main__':unittest.main()
