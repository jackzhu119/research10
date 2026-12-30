"""Small exhaustive alternatives to the analytical and grouping calculations."""
from itertools import product,permutations,combinations
from unittest import TestCase
import numpy as np
from scipy.stats import rankdata
from sklearn.covariance import oas
from cycle_bias import forecast
from fixed_fold import balanced
from fold_exposure import probe,predict,combine,pairs,summarize
from flash_lda import head,moments,margin,combine as pool
from role_groups import repetition,witness,components,product as independent
from temporal_folds import blind,contact,cut
from slot_risk import profile


def brute(n,k,r,folds,exact):
    """Count every ordered inclusion and credit, independent of formula."""
    y=np.tile(np.arange(n)<k,r)
    N=len(y)
    v=np.zeros(7)
    # Full iid assignment or all subsets of one held fold (uniform).
    if exact:q=(np.isin(np.arange(N),u) for u in combinations(range(N),N//folds))
    else:q=(np.array(u)==0 for u in product(range(folds),repeat=N))
    for test in q:
        score=np.zeros(N);flag=np.zeros(N)
        for j in np.flatnonzero(test):
            block=np.arange(N)//n==j//n
            possible=[z for z in combinations(np.flatnonzero(block),k)
                if all((l in z)==y[l]for l in np.flatnonzero(block&~test))]
            score[j]=sum(j in z for z in possible)/len(possible)
            flag[j]=(score[j]==1.)-(score[j]==0.).astype(int)
        v[0]+=np.count_nonzero(flag)
        v[1]+=np.sum(test)
        for a,b in product(np.flatnonzero(y&test),np.flatnonzero(~y&test)):
            v[2]+=int(score[a]>score[b])+.5*int(score[a]==score[b])
            v[3]+=int(flag[a]>flag[b])+.5*int(flag[a]==flag[b])
            v[4]+=1
            if a//n!=b//n:
                v[5]+=int(flag[a]>flag[b]);v[6]+=1
    return dict(fraction_forced=v[0]/v[1],command_auc=v[2]/v[4],
              command_force_only_auc=v[3]/v[4],cross_loss_fraction=v[5]/v[6])


class Formula(TestCase):
    def test_independent_and_fixed(self):
        for n,k,r,f in [(2,1,2,2),(3,1,2,3),(3,2,2,2),(4,2,2,2),(2,1,3,2)]:
            for fixed in (False,True):
                z=balanced(n,k,r,1,f)if fixed else forecast(n,k,r,f)
                for h,w in brute(n,k,r,f,fixed).items():self.assertAlmostEqual(w,z[h],13)

    def test_guardrails(self):
        for v in [(12,0,3,5),(5,5,1,2),(3,1,0,3),(8,1,3,1),(12,1,True,4)]:
            with self.assertRaises(ValueError):forecast(*v)
        with self.assertRaises(ValueError):balanced(13,2,3,1,5)
        with self.assertRaises(ValueError):balanced(2,1,2,1,4)
        self.assertEqual(forecast(6,1,1)['command_auc'],.5)

    def test_permutation_variance(self):
        a=np.array([[1,0,0],[.2,.4,.4],[0,.3,.7]])
        y=np.array([[0,1,2],[1,1,0]])
        for x in [y,np.vstack([y[0],y[1,::-1]]),np.tile(y[0],(2,1))]:
            z=profile(a,x,x)
            same=[];diff=[]
            for r in permutations(range(3)):
                same.append(a[np.arange(3),x[:,r]].mean())
                for t in permutations(range(3)):
                    diff.append(a[np.arange(3),np.stack([x[0,list(r)],x[1,list(t)]])].mean())
            for key,b in [('balanced',same),('ind',diff)]:
                self.assertAlmostEqual(np.mean(b),z['expected'])
                self.assertAlmostEqual(np.max(b),z[key+'_max'])
                self.assertAlmostEqual(np.std(b),z[key+'_sd'])
        self.assertEqual(z['all_rules_nonincrease'],0)
        self.assertAlmostEqual(z['all_rules_ratio'],2.)

    def test_role_counter(self):
        y=np.array([1,0,1,0,0,1,0,1,0,0,1,1])
        ix=np.arange(12).reshape(1,12)
        f=np.array([0,1,0,1,1,0,0,0,1,0,0,1])
        q,h,bad=probe(y,ix,f,4,2,check=True)
        self.assertEqual(bad,0)
        s=combine(np.arange(12),h)
        ks,r=pairs(y[ix],f[ix],4,dict(forced=s[ix],quota=q[ix]))
        self.assertEqual(summarize(ks,r)['cycle_quota'],.5)
        self.assertTrue(np.array_equal((h>0)[h!=0],y[h!=0]))
        with self.assertRaises(ValueError):predict(y,np.array([[0,0,2,3]]),4,2)
        with self.assertRaises(ValueError):predict(y,np.array([[0,1,2,12]]),4,2)

    def test_oas(self):
        rng=np.random.default_rng(21)
        for d in [3,7,20]:
            x=rng.normal(size=(44,d))*np.arange(1,d+1)
            y=np.arange(len(x))%2
            a=head(pool(moments(x[:9],y[:9]),moments(x[9:],y[9:])))
            m=np.stack([x[y==j].mean(0)for j in range(2)])
            g,_=oas(x-m[y],assume_centered=True)
            expected=(x-m.mean(0))@np.linalg.solve(g,m[1]-m[0])
            np.testing.assert_allclose(expected,margin(a,x),atol=1.e-11,rtol=0.)


class Grouping(TestCase):
    def test_clock(self):
        q=np.random.default_rng(662)
        for n in (1,7,58,1000):
            r=q.integers(0,5,n);s=q.integers(0,500,n);f=q.integers(0,4,n)
            x=(r[:,None]==r)&(f[:,None]!=f)&(abs(s[:,None]-s)<50)
            z,k=contact(r,s,f,50)
            np.testing.assert_array_equal(z,x.sum(0))
            self.assertEqual(k,x.sum()//2)
        self.assertEqual(contact([0,0],[100,900],[0,1],800)[1],0)
        with self.assertRaises(ValueError):contact([0],[-1],[0],1)

    def test_fallback(self):
        g=np.arange(30).reshape(5,6)
        f,t=blind(37,g,6,seed=10)
        self.assertEqual(len(np.unique(f)),5)
        self.assertEqual(len(set(t[30:])),1)
        self.assertEqual(len(set(f[30:])),1)
        self.assertEqual(cut(f[:30],6),(0,0))
        self.assertEqual(cut(np.arange(18)%2,6),(3,18))
        with self.assertRaises(ValueError):blind(40,g,4)
        with self.assertRaises(ValueError):blind(40,np.vstack([g,g]),6)
        with self.assertRaises(ValueError):blind(32,g,6,7)

    def test_prior_criterion(self):
        # All 3-row 3-key incidence tables and cuts. Two-point priors suffice.
        for bits in product(range(2),repeat=9):
            a=np.array(bits).reshape(3,3)
            for cut in [np.array([0,0,1]),np.array([0,1,0]),np.array([1,0,0])]:
                w=witness(a,cut)
                varying=any(len(np.unique(cut[a[:,j]!=a[:,k]]))==2 for j,k in combinations(range(3),2))
                self.assertEqual(w is not None,varying)
                if w is not None:
                    i,j,s,t=w
                    self.assertNotEqual(cut[i],cut[j])
                    self.assertTrue(np.all(a[[i,j],s]!=a[[i,j],t]))

    def test_product_and_parity(self):
        a=np.array([[1,1,0,0],[1,0,1,0],[1,0,0,1]])
        z,ok=components(a)
        self.assertFalse(ok)
        self.assertEqual(len(set(z)),3)
        with self.assertRaises(ValueError):independent(a,z[:2])
        b=np.vstack([a[:2],1-a[:2],a[0]])
        z,ok=components(b)
        self.assertTrue(ok)
        self.assertEqual(len(set(z)),2)
        self.assertTrue(independent(b,z))
        for f in product(range(2),repeat=len(b)):
            if independent(b,f):
                self.assertTrue(all(len(set(np.array(f)[z==j]))==1 for j in set(z)))

    def test_roles_vs_explicit_enumeration(self):
        r=np.random.default_rng(0)
        for n,k in [(3,2),(5,1),(6,3)]:
            a=np.array([r.permuted(np.broadcast_to(np.arange(n)<k,(9,n)),axis=1).T for _ in range(4)])
            for out in repetition(a.reshape(4*n,-1),n):
                fixed=[];twice=[]
                for c in range(9):
                    u=z=0
                    for j in range(4):
                        used={'none':[],'next':[(j+1)%4],'others':[i for i in range(4)if i!=j]}[out['mode']]
                        pos=[m for m in range(9)if np.array_equal(a[used,:,m],a[used,:,c])]
                        y=a[j,:,c];b=a[j][:,pos].sum(1)
                        u+=np.count_nonzero((b==0)|(b==len(pos)))
                        z+=int(2*rankdata(b)[y].sum()-k*(k+1))
                    fixed.append(u);twice.append(z)
                np.testing.assert_array_equal(out['forced'],fixed)
                np.testing.assert_array_equal(out['twice'],twice)
