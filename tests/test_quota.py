import itertools,unittest
import numpy as np
from scipy.special import logsumexp
from quota import infer,apply,normalize,compare,greedy

def direct(x,q):
    labels=np.repeat(np.arange(len(q)),q)
    a=np.array(sorted(set(itertools.permutations(labels))))
    likelihood=x[np.arange(len(x)),a[:,:len(x)]]
    def marginal(weights,t):
        w=weights-logsumexp(weights)
        return np.array([logsumexp(w[a[:,t]==k]) for k in range(len(q))])
    full=likelihood.sum(1)
    Z=logsumexp(full)-np.log(len(a))
    Z-=logsumexp(x+np.log(q)-np.log(sum(q)),axis=1).sum()
    return np.array([[marginal(v,t) for v in (likelihood[:,:t].sum(1),likelihood[:,:t+1].sum(1),full)]
                    for t in range(len(x))]),Z

class TestQuota(unittest.TestCase):
    def test_exact(self):
        rng=np.random.default_rng(420)
        for q in [(1,1),(1,1,1),(1,1,1,1),(2,2),(2,1,2),(2,2,2)]:
            x=rng.normal(size=(3,sum(q),len(q)))*5
            got=infer(x,q,smooth=True)
            for i,X in enumerate(x):
                expect,Z=direct(X,q)
                for j,key in enumerate(['past','prefix','offline']):
                    np.testing.assert_allclose(got[key][i],expect[:,j],atol=1.e-12)
                self.assertAlmostEqual(got['increment'][i].sum(),Z,places=11)
            np.testing.assert_allclose(np.exp(got['offline']).sum(1),np.broadcast_to(q,(len(x),len(q))))
            for t in range(1,sum(q)+1):
                y=infer(x[:,:t],q)
                for key in y:np.testing.assert_array_equal(got[key][:,:t],y[key])
    def test_contrast(self):
        t=np.random.default_rng(100).normal(size=27)
        s=np.stack([np.zeros_like(t),t],axis=-1)
        out,z=compare(s,[1,1]);diff=out['prefix'][:,1]-out['prefix'][:,0]
        np.testing.assert_allclose(diff[::2],t[::2])
        np.testing.assert_allclose(diff[1::2],t[1::2]-t[:-1:2])
        np.testing.assert_allclose(z[:-1].reshape(-1,2,2).sum(1),1)
    def test_shift_and_relabel(self):
        s=np.random.default_rng(0).normal(size=(28,4))
        q=(1,)*4;out,_=compare(s,q);h=[3,1,2,0]
        y,_=compare(s[:,h]+np.arange(len(s))[:,None],q)
        for k,v in out.items():
            np.testing.assert_allclose(v[:,h],y[k],atol=1.e-12)
        np.testing.assert_allclose(out['shifted'][1:],apply(s[1:],q)['prefix'])
        np.testing.assert_allclose(out['shifted'][0],out['unary'][0])
        with self.assertRaises(ValueError):infer(s[None],q)
        self.assertTrue(np.isfinite(infer((s[:4]*1.e4)[None],q)['prefix']).all())
