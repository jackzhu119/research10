import unittest
from itertools import product,combinations
import numpy as np
from flash_certificate import split,geometry,score,witness


def design(m):
    a=np.zeros((2*m+2,2),int)
    a[0]=1
    a[1:1+m,0]=1
    a[1+m:1+2*m,1]=1
    return a


class TestCertificate(unittest.TestCase):
    def test_full_enumeration(self):
        # Every four-level score assignment to two groups up to 8 slots incl. ties.
        for k in range(1,4):
            a=design(k)
            x=np.array(list(product(range(4),repeat=len(a))))
            q=score(a,x)
            pos=a[:,0]>0
            c=x[:,pos,None]-x[:,None,~pos]
            loss2=((c<0)*2+(c==0)).sum((1,2))
            np.testing.assert_array_equal(loss2,q['loss2'][:,0])
            for method,key in [('raw','bound_sum'),('rank','bound_rank')]:
                error=q[method][:,0]<=q[method][:,1]
                self.assertGreaterEqual(loss2[error].min(),q[key][0])
            self.assertGreaterEqual(q['loss2'].sum(1).min(),2*k*k)

    def test_witness(self):
        for k in range(1,31):
            a=design(k)
            q=score(a,witness(a,0,1,'sum'))
            self.assertLess(q['raw'][0],q['raw'][1])
            self.assertEqual(2*k,q['loss2'][0])
            r=score(a,witness(a,0,1,'rank'))
            self.assertEqual(r['loss2'][0],k*k)
            self.assertEqual(r['loss2'][1],k*k)
            self.assertEqual(r['rank'][0],r['rank'][1])

    def test_alias(self):
        a=design(0)
        self.assertEqual(geometry(a)[1].sum(),0)
        u,v,k=split(a,[1.,0.])
        self.assertEqual(k,0)
        self.assertEqual(u.sum(),0)
        self.assertEqual(v.sum(),1)
        with self.assertRaises(ValueError):witness(a,0,1,'sum')

    def test_minimum_norm(self):
        rng=np.random.default_rng(619)
        for h in [2,4,6]:
            a=np.eye(h,dtype=int)[np.stack(np.divmod(np.arange(h*h),h))].transpose(0,2,1).reshape(2*h,h*h)
            t=np.concatenate([a[rng.permutation(2*h)]for _ in range(5)])
            x=rng.normal(size=(20,len(t)))
            v,n,d=split(t,x)
            self.assertEqual(d,2*(h-1))
            np.testing.assert_allclose(np.ptp(n@t,axis=1),0.,atol=1.e-11)
            np.testing.assert_allclose(np.sum(v*n,axis=1),0.,atol=1.e-11)
            np.testing.assert_allclose(v+n,x,atol=1.e-12)
            np.testing.assert_allclose(split(t,n)[0],0.,atol=1.e-12)
            np.testing.assert_allclose(split(t,v)[0],v,atol=1.e-12)

    def test_changed_order(self):
        a=design(5)
        x=np.arange(len(a))-.2
        z=score(a,x)
        ids=np.arange(len(x))[::-1]
        q=score(a[ids],x[ids])
        for name in z:np.testing.assert_allclose(z[name],q[name])
        np.testing.assert_equal(score(a,np.exp(.03*x))['rank'],z['rank'])

    def test_bad_format(self):
        for a in [np.ones((3,4)),np.zeros((2,3)),np.array([[0,1],[0,1]]),np.eye(3)*2]:
            with self.assertRaises(ValueError):geometry(a)
        for x in [[1.,0.,float('nan'),1.],[2.,3.],[1.,float('inf'),1.,1.]]:
            with self.assertRaises(ValueError):score(design(1),x)
