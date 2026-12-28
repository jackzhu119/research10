"""S586. Synthetic checks independent of the downloaded source."""
from itertools import permutations
import numpy as np
from speller_audit import aggregate,center,top,shuffled_prior,margins


def run():
    rng=np.random.default_rng(586)
    cases=0
    for j in (2,3,8,36):
        for _ in range(40):
            n=7
            a=np.concatenate([rng.permutation(np.eye(j))for _ in range(2)])
            y=rng.integers(0,j,size=n)
            x=rng.integers(-4,5,(n,2*j))
            row=rng.integers(-8,9,(n,1))
            prior=rng.integers(-4,5,2*j)
            b=aggregate(prior,a,2*j)
            s=aggregate(x,a,2*j)
            z=aggregate(x+prior+row,a,2*j)
            np.testing.assert_allclose(z,s+b+2*row)
            np.testing.assert_allclose(center(s),center(z),atol=1.e-12)
            np.testing.assert_allclose(margins(z,y),margins(s,y))
            np.testing.assert_array_equal(top(center(z),y),top(center(s),y))
            ix=rng.permutation(n)
            np.testing.assert_allclose(center(z[ix]),center(s)[ix],atol=1.e-12)
            expected=np.mean([top(s+np.roll(b,i),y)for i in range(j)],0)
            actual,direct=shuffled_prior(s,b,y)
            np.testing.assert_allclose(actual,expected)
            np.testing.assert_allclose(direct,np.ones(n)/j)
            cases+=1
    x=np.zeros((2,3))
    np.testing.assert_allclose(top(x,np.arange(2)),np.ones(2)/3)
    z=np.eye(2)
    assert np.all(margins(z,np.arange(2))==2)and np.all(margins(z[:,::-1],np.arange(2))==-2)
    print('stationary tests passed',cases)


if __name__=='__main__':run()
