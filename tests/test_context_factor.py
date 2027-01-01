from itertools import permutations
import shutil,unittest
import numpy as np
from context_factor import arrays,fit,view,contributions,measured,direct,shuffled_now,split_max
from context_reduce import build


class Factor(unittest.TestCase):
    def test_augmented(self):
        raw=np.random.default_rng(780).normal(size=(6,4));a=view(raw)
        h,b,e=arrays(raw)
        brute=[]
        for q in range(3,len(a)):
            w=list(permutations([i for i in range(len(a))if i!=q],3))
            brute.append(a[np.asarray(w)].mean(0))
        np.testing.assert_allclose(brute,np.repeat(e[:,None],3,axis=1))
        y=[1,0,0]
        active,bank=fit([(raw,y)])
        np.testing.assert_allclose(bank[4,0],e[1:].mean(0))
        np.testing.assert_allclose(bank[3,0],b[1:].mean(0))
        s=contributions((active,bank),raw)
        out=shuffled_now(s)
        ref=[]
        for p in permutations(range(3)):
            w=s.copy();w[3,3:]=s[3,np.array(p)+3]
            ref.append(measured(w)[[0,2]])
        np.testing.assert_allclose(out,np.mean(ref,axis=0))
        for x in [raw[:3],raw[:,:1]]:
            with self.assertRaises(ValueError):arrays(x)
        with self.assertRaises(ValueError):fit([(raw,[1,2,4])])

    @unittest.skipUnless(shutil.which('g++'),'C++ compiler needed for large exact reduction')
    def test_cpp(self):
        run=build()
        rng=np.random.default_rng(779)
        for n,k in [(4,1),(5,6),(8,4),(10,5),(12,7)]:
            for scale in [0.,.5,1.e-13]:
                s=rng.integers(9,size=(5,n,k))*scale
                y=rng.integers(-1,k,n-3)
                out,m=run(s,y)
                q=direct(s)
                np.testing.assert_allclose(q[:,np.arange(n-3),y]*(y>=0),out,rtol=0,atol=1.e-12)
                with self.assertRaises(ValueError):run(s,y[:-1])
