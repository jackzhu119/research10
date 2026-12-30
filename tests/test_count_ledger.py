"""Exact pair inclusion, ratio and finite-population checks on all assignments."""
from itertools import combinations,product
from fractions import Fraction
import unittest
import numpy as np
from count_ledger import Ledger,remaining,chance,pairs,audit


def manual(y,x,g):
    t=[(x[i],x[j])for i,j in product(range(len(y)),repeat=2)
       if y[i]and not y[j]and g[i]==g[j]]
    return [len(t),sum(a>b for a,b in t),sum(a==b for a,b in t)]


def enumerate_all(n,k,c,scheme):
    y=np.tile(np.arange(n)<k,c).astype(int)
    group=np.repeat(np.arange(c),n)
    # Fixed heterogeneous scores, including ties and unequal within and
    # between performance. All assignments labelled, not quotient partitions.
    x=np.random.default_rng(673+n*c*k).integers(0,7,len(y))
    slots=np.arange(len(y))
    full,w,t=manual(y,x,np.zeros_like(y))
    target=(w+t/2)/full
    rates=[];weighted=[]
    seen=both=0
    for choice in combinations(slots,len(slots)//2):
        f=np.zeros(len(y),int);f[list(choice)]=1
        if scheme=='stratified'and y@f*2!=sum(y):continue
        a=Ledger(y,f,group,n,k,scheme)
        r=a.evaluate(x)
        assert [r['between_'+k]+r['within_'+k]for k in ['pairs','wins','ties']]==manual(y,x,a.group)
        assert [r['within_'+k]for k in ['pairs','wins','ties']]==manual(y,x,a.repeat)
        # Positive in repetition zero, negative in repetition one.
        seen+=int(f[0]==f[2*n-1]);both+=int(a.group[0]==a.group[2*n-1])
        if r['status']=='supported':rates.append(r['estimate'])
        weighted.append(r['weighted'])
    p,q=chance(c,n,k,2,scheme)
    assert p==Fraction(seen,len(weighted))
    assert q==Fraction(both,seen)
    if q:
        np.testing.assert_allclose(np.mean(rates),target,atol=1e-13,rtol=0)
        np.testing.assert_allclose(np.mean(weighted),target,atol=1e-13,rtol=0)
    else:assert not rates and np.isnan(weighted).all()
    return len(weighted),len(rates),target


class LedgerTests(unittest.TestCase):
    def test_exact(self):
        for n,k,c in [(2,1,2),(2,1,4),(3,1,4),(3,2,4),(4,2,2),(5,1,2),(4,1,3)]:
            for scheme in ['stratified','fixed']:
                if scheme=='stratified' and k*c%2:continue
                with self.subTest(n=n,k=k,c=c,scheme=scheme):enumerate_all(n,k,c,scheme)

    def test_direct(self):
        z=np.random.default_rng(674)
        for _ in range(60):
            y=z.integers(2,size=38);group=z.integers(8,size=len(y))
            score=z.choice([-np.inf,-3.,0.,.2,.3,np.inf],len(y))
            np.testing.assert_array_equal(pairs(y,score,group),manual(y,score,group))

    def test_transform(self):
        y=np.tile([0,0,0,1,1],16);g=np.repeat(np.arange(16),5)
        z=np.random.default_rng(676)
        f=z.permutation(np.arange(len(g))%4)
        a=Ledger(y,f,g,5,2,'fixed')
        x=z.integers(0,5,len(y))
        v=(1+a.group)*x+77*a.group
        v=np.where(a.r==0,-np.inf,np.where(a.s==0,np.inf,v))
        r=a.evaluate(x);s=a.evaluate(v)
        assert s['status']=='supported'
        for key in ['estimate','weighted','matched','within','between','within_wins','within_ties','between_wins','between_ties']:
            self.assertEqual(r[key],s[key])
        self.assertEqual(a.evaluate(a.q)['estimate'],.5)
        p=z.permutation(len(g))
        self.assertEqual(audit(y[p],v[p],f[p].astype(str),g[p].astype(str),5,2,'fixed'),s)

    def test_training_only(self):
        y=np.tile([1,0,0,1],7);g=np.repeat(np.arange(7),4)
        m=np.arange(len(g))%3==1
        t=np.where(m,-1,y)
        r,s=remaining(t,g,7,4,2)
        np.testing.assert_array_equal(r,np.bincount(g[m],weights=y[m])[g[m]])
        np.testing.assert_array_equal(s,np.bincount(g[m],weights=1-y[m])[g[m]])

    def test_refuse(self):
        y=np.array([1,0,1,0]);g=[0,0,1,1]
        a=Ledger(y,y,g,2,1,'fixed')
        r=a.evaluate(y)
        assert r['status']=='insufficient'and np.isnan(r['estimate'])
        for args in [(y,y,[0,0,0,0],2,1),(y,y,g,2,1,'stratified'),(y,[0]*4,g,2,1),
                     (y,[1],g,2,1),([1,1,0,0],y,g,2,1),(y,y,g,1,1),(y,y,g,2,1,'other')]:
            with self.assertRaises(ValueError):Ledger(*args)
        with self.assertRaises(ValueError):a.evaluate([0,1,np.nan,1])
        with self.assertRaises(ValueError):a.evaluate(y[:,None])
        with self.assertRaises(ValueError):a.evaluate(y.astype(str))


if __name__=='__main__':unittest.main()
