import unittest
import numpy as np
from interval_integral import projection,units,matrix_score,assign,predict,theory


class Integrals(unittest.TestCase):
    def test_mass(self):
        z=np.random.default_rng(1).standard_normal((4,150,7))
        grid=np.ceil(12.5*np.arange(13)).astype(int)
        f=np.stack([z[:,i:j].mean(1)for i,j in zip(grid[:-1],grid[1:])],axis=1)
        op,aligned=projection(grid-47,25)
        self.assertTrue(aligned.all())
        np.testing.assert_allclose(op@f,z.reshape(4,6,25,7).mean(axis=2),atol=1e-14)
        self.assertGreater(np.max(abs(op@f-f.reshape(4,6,2,7).mean(2))),1.e-3)
        self.assertTrue((op>=0).all())
        np.testing.assert_allclose(op.sum(1),1)

    def test_partial(self):
        grid=np.array([-4,1,5,12,15,19])
        weights,aligned=projection(grid,6)
        self.assertFalse(aligned.all())
        # Independent sample-and-hold construction.
        dense=np.repeat(np.eye(5),np.diff(grid),axis=0)
        np.testing.assert_allclose(weights,dense[:18].reshape(3,6,5).mean(1))
        for bad,delta in [([1,3,3],1),([3,1,0],1),([0,1,2],1),([1,2,3],0),([1,2,9],1.5)]:
            with self.assertRaises(ValueError):projection(bad,delta)

    def test_alias(self):
        g=tuple(np.ceil(12.5*np.arange(13)).astype(int).tolist())
        self.assertAlmostEqual(theory(g,25,25,'integral'),1)
        self.assertAlmostEqual(theory(g,25,50,'integral'),-.2)
        self.assertAlmostEqual(theory(g,25,50,'previous'),1)
        self.assertLess(theory(g,25,25,'previous'),1)

    def test_shuffled_and_affine(self):
        rng=np.random.default_rng(0)
        raw=rng.normal(size=(825,5))
        grid=np.ceil(12.5*np.arange(13)).astype(int)
        x=raw[np.arange(28)[:,None]*25+np.arange(150)]
        v=units(grid)@x
        u=rng.permutation(len(v))
        q=v[u]*rng.uniform(.1,10,(len(v),1,1))+rng.normal(size=(len(v),1,5))
        first,route,links=predict(q,grid,25)
        self.assertEqual(u[first],0)
        np.testing.assert_array_equal(u[route],np.arange(28))
        np.testing.assert_array_equal(u[links[route[:-1]]],np.arange(1,28))
        self.assertEqual(links[route[-1]],28)
        np.testing.assert_allclose(matrix_score(v[u],2),matrix_score(q,2),atol=1e-13)

    def test_cycles_rejected(self):
        high=np.array([[0,9,0],[9,0,0],[0,0,0]],float)
        a,b,c=assign(high)
        self.assertIsNone(b)
        self.assertEqual(a,2)
        np.testing.assert_array_equal(c,[1,0,3])
        with self.assertRaises(ValueError):assign(np.zeros((4,5)))
        with self.assertRaises(ValueError):matrix_score(np.zeros((4,3,1)),2)


if __name__=='__main__':unittest.main()
