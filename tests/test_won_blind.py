import unittest
import numpy as np
from won_blind import complete,windows,projection,blinded,log_odds
from verify_won_blind import validate


class BlindOmission(unittest.TestCase):
    def test_exact_intervention(self):
        rng=np.random.default_rng(816)
        full=np.arange(21)*51+500
        z=np.stack([full+2400*i for i in range(15)])
        u=np.arange(21)
        t=np.stack([a[(u==j+3)|(abs(u-j-3)>3)]for j,a in enumerate(z)])
        a,ix,ok=complete(t)
        self.assertTrue(ok.all())
        np.testing.assert_array_equal(z.ravel(),a)
        x=rng.standard_normal((a.max()+520,32)).astype('f4')
        A=projection(x,t)
        np.testing.assert_array_equal(A,projection(x,a)[ix])
        np.testing.assert_allclose(A.reshape(-1,12,32).sum(2),0,atol=1e-14)
        for name,times,n in [('recorded',t.ravel(),15),('completed',a,21)]:
            order=rng.permutation(len(times))
            q=blinded(windows(x[:,0],times[order]))
            stat=validate({name+'_'+k:v for k,v in q.items()},{name:order},name,times,np.repeat(np.arange(15),n))
            self.assertEqual(stat['timed'],15)
            self.assertEqual(stat['spurious']+stat['absent'],0)
            b=q['lead'][np.argsort(order)]
            if name=='recorded':np.testing.assert_array_equal(b.reshape(15,15),np.eye(15,dtype=bool))
            else:self.assertFalse(b.any())

    def test_unsupported(self):
        a=np.arange(15)*51+500
        b=a.copy();b[1]+=5
        e,i,ok=complete(np.stack([a,b+2400]))
        self.assertFalse(ok.any())
        np.testing.assert_array_equal(i,np.arange(30))
        with self.assertRaises(ValueError):windows(np.zeros(200),a)
        z=np.arange(12)==5
        self.assertGreater(log_odds(z,z),0)
        self.assertLess(log_odds(z,~z),0)
