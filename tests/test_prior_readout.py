"""Independent exact enumeration of test sets, including unequal class counts."""
from itertools import combinations,product
from collections import Counter
import unittest
import numpy as np
from sklearn.model_selection import StratifiedKFold
from prior_readout import forecast,fold_sizes,session_law,update
from stratified_risk import exact


def enumerate_folds(C,n,k,F,constant):
    y=np.tile(np.arange(n)<k,C).astype(int)
    # Integers include exact ties, and different within/between performance.
    x=np.zeros(len(y))if constant else np.random.default_rng(680+C*n*k).integers(-2,3,len(y))
    def credit(v):
        t=v[:p,None]-v[None,p:]
        return ((t>0).sum()+.5*(t==0).sum())/t.size
    fold_aucs=[];certain=0
    for p,q in fold_sizes(C,n,k,F):
        rows=[]
        for pos,neg in product(combinations(np.flatnonzero(y),p),combinations(np.flatnonzero(1-y),q)):
            i=np.array(pos+neg)
            # Only for this independent test, count the included role bits directly.
            c=i//n
            r=np.bincount(c[:p],minlength=C)[c]
            s=np.bincount(c[p:],minlength=C)[c]
            raw=x[i].astype(float)
            hard=np.where(r==0,-np.inf,np.where(s==0,np.inf,raw))
            with np.errstate(divide='ignore'):
                actual=raw+np.log(r)-np.log(s)
            np.testing.assert_allclose(actual,update(raw,r,s),atol=1e-14,rtol=0)
            rows.append([int(np.isinf(hard).sum()),credit(raw),credit(r/(r+s)),credit(hard),
                         credit(update(raw,r,s))])
        m=np.mean(rows,0)
        certain+=m[0]
        fold_aucs.append(m[1:])
    v=forecast(y,x,n,k,F)
    np.testing.assert_allclose([v[j]for j in ('raw','quota','hard','updated')],np.mean(fold_aucs,0),
                               rtol=0,atol=1e-12)
    np.testing.assert_allclose(v['known_fraction'],certain/len(y),atol=1e-12,rtol=0)
    if constant:np.testing.assert_almost_equal(v['updated'],v['quota'])


class TestPrior(unittest.TestCase):
    def test_exact(self):
        for d in [(3,3,1,2),(3,2,1,2),(2,4,2,3),(2,5,2,2),(3,3,2,3),(3,4,2,4)]:
            for b in [False,True]:enumerate_folds(*d,b)

    def test_design_only(self):
        for n,k,R,U in [(13,2,15,155),(12,2,10,20),(12,2,15,5),(4,3,5,9),(6,1,2,5)]:
            y=np.tile(np.arange(n)<k,R*U)
            d=exact(n,k,R,U)
            v=forecast(y,np.zeros(y.shape),n,k)
            for a,b in [('quota','session_auc'),('hard','session_force_only_auc'),('known_fraction','fraction_forced')]:
                self.assertAlmostEqual(v[a],d[b],places=12)

    def test_stratified_sizes(self):
        for C,n,k,F in [(48,12,2,5),(7,3,2,5),(3,2,1,2),(7,5,2,4),(3,6,3,7)]:
            ref=Counter(fold_sizes(C,n,k,F))
            y=np.tile(np.arange(n)<k,C).astype(int)
            for a in [y,y[::-1]]:
                z=StratifiedKFold(F,shuffle=True,random_state=681)
                self.assertEqual(ref,Counter((int(a[i].sum()),int(len(i)-a[i].sum()))for _,i in z.split(a,a)))

    def test_bad(self):
        for d in [(1,6,1,2),(3,5,0,2),(2,3,1,3),(3,6,1,1)]:
            with self.assertRaises(ValueError):session_law(*d)
        for x,r,s in [([1],[0],[0]),([1],[1],[-1]),([np.nan],[1],[2]),([1,2],[1],[0])]:
            with self.assertRaises(ValueError):update(x,r,s)
        with self.assertRaises(ValueError):forecast([1,1,0,0],[1,2,3,4],2,1,2)
        with self.assertRaises(ValueError):forecast([1,0,1,0],[1,2,np.inf,4],2,1,2)


if __name__=='__main__':unittest.main()
