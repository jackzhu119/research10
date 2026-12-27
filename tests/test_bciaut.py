import unittest
import numpy as np
from bciaut_scores import predict
from verify_bciaut_scores import correct,order_objects
from bciaut_prompts import counts,repeated


class ClinicalTests(unittest.TestCase):
    def test_ties(self):
        x=np.zeros((2,8,3));y=np.array([6,2])
        np.testing.assert_equal(correct(x,y),np.ones((2,3))/8)
        x[1,2,:]=3
        self.assertTrue(np.all(correct(x,y)[1]==1))

    def test_verified(self):
        rng=np.random.default_rng(552)
        a=np.stack([rng.permutation(8)for _ in range(50*5)]).ravel()
        u=order_objects(a[:,None],a)
        np.testing.assert_array_equal(u[:,:,:,0],np.broadcast_to(np.arange(8),(50,5,8)))
        self.assertTrue((counts(np.zeros((0,50),int))==0).all())
        self.assertEqual(repeated(np.zeros((14,7,50)))['distinct'],1)

    def test_held_roles(self):
        a=np.array([True,False,False,True,False])
        t=np.arange(5)<3
        e=np.array([[0,1],[1,2],[0,3],[2,4],[3,4]])
        z,b=predict(a,t,~t,e)
        q,s=predict(a^~t,t,~t,e)
        np.testing.assert_equal(z,[False,True])
        np.testing.assert_equal(z,q)
        self.assertEqual(b,s)
