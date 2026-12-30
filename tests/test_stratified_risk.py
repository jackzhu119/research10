from itertools import combinations,product
import unittest
import numpy as np
from stratified_risk import exact,picks


def list_cases(n,k,r,c,folds):
    # Exhaust every admissible class-specific fold, pooling event pairs.
    q=n*r*c
    y=np.arange(q)%n<k
    pos=list(combinations(np.flatnonzero(y),int(y.sum())//folds))
    neg=list(combinations(np.flatnonzero(~y),int((~y).sum())//folds))
    targets=np.arange(q)//n
    total=np.zeros(12)
    for x,t in product(pos,neg):
        test=np.array(x+t)
        a=np.bincount(targets[test],minlength=r*c)
        b=np.bincount(targets[np.array(x)],minlength=r*c)
        p=targets[np.array(x)];m=targets[np.array(t)]
        score=b[p,None]*a[m]-b[m]*a[p,None]
        same=p[:,None]==m
        char=p[:,None]//r==m//r
        plus=b[p]==a[p];minus=b[m]==0
        force=plus[:,None]|minus
        credit=(score>0)+.5*(score==0)
        total+=[plus.sum(),minus.sum(),len(p),len(m),credit.sum(),credit.size,
                credit[~same].sum(),(~same).sum(),credit[char].sum(),char.sum(),
                force.sum(),(.5+.5*force).sum()]
    a,b,A,B,s,S,t,T,u,U,v,w=total
    return dict(positive_force=a/A,negative_force=b/B,fraction_forced=(a+b)/(A+B),
        session_auc=s/S,between_auc=t/T,command_auc=u/U,cross_loss_fraction=v/T,
        session_force_only_auc=w/S)


class Forecast(unittest.TestCase):
    def test_class_balancing(self):
        for spec in [(2,1,2,1,2),(3,1,3,1,3),(3,2,2,2,2),(4,2,2,1,2),
                     (3,1,1,4,2),(4,1,2,2,4),(5,3,2,1,2)]:
            r=exact(*spec)
            for name,u in list_cases(*spec).items():
                self.assertAlmostEqual(r[name],u,13)

    def test_checks(self):
        for spec in [(3,1,1,1,2),(13,2,11,1,5),(5,0,5,5,5),(13,2,15,3,1),(13,2,1,True,5)]:
            with self.assertRaises(ValueError):exact(*spec)
        with self.assertRaises(ValueError):picks(4,2,3,2)
        x=exact(13,2,15,160)
        self.assertEqual(x['held_pairs'],4800*26400//5)
        self.assertLess(x['within_auc'],x['command_auc'])
        self.assertLess(x['command_auc'],x['session_auc'])
        self.assertLess(x['session_auc'],x['between_auc'])
