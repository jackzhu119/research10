"""No real recordings are used by this test suite."""
import unittest
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'audit'))
from grenoble import parse
from grenoble_design import create,audit
from grenoble_auc import compare
from grenoble_pairs import grid,same_pairs,curves,targets


def display():
    g=np.random.default_rng(142)
    c=np.concatenate([g.permutation(12)for _ in range(60)])
    b=np.arange(720)//60
    target=np.arange(12)*3
    y=((c==target[b]//6)|(c==6+target[b]%6)).astype(int)
    return dict(y=y,code=c,block=b,tick=np.arange(len(c))*88+np.arange(len(c))//12*513)


def recording():
    r=display()
    a=np.zeros((r['tick'][-1]+600,22))
    r['tick']+=10
    a[r['tick'][::60]-6,17]=100
    a[r['tick'][11::12]+5,17]=102
    y=r['y'];c=r['code']
    a[r['tick'],17]=20*(1+c//6)+c%6+40*y
    a[r['tick'],18]=y;a[r['tick'],19]=1-y
    return r,a


class TestGrenoble(unittest.TestCase):
    def test_raw(self):
        r,a=recording()
        _,v,s=parse('pc',a)
        for k in r:np.testing.assert_array_equal(v[k],r[k])
        self.assertEqual(s['dropped'],0)
        a[r['tick'][0]+512,1]=np.nan
        X,v,s=parse('vr',a)
        self.assertTrue(np.isfinite(X).all())
        self.assertEqual((s['missing_rounds'],s['events']),(1,708))
        a[r['tick'][0]+513,1]=np.nan
        with self.assertRaises(ValueError):parse('vr',a)

    def test_dry(self):
        r,a=recording()
        a=a[:,:19].copy()
        a[r['tick'],18]+=1
        a[r['tick'][59::60]+7,17]=104
        _,v,s=parse('dry',a[:-120])
        self.assertEqual((s['blocks'],s['edge_rounds']),(12,1))
        np.testing.assert_array_equal(r['block'][:-12],v['block'])

    def test_contact(self):
        r=display();y=r['y']
        f=create(y,r['block'],2,21,27)
        a=list(audit('vr',21,r,27,f))
        self.assertGreater(a[0]['auc_quota'],.5)
        self.assertGreater(a[0]['contact'],0)
        self.assertEqual([v['contact']for v in a[1:]],[0,0])
        self.assertGreater(a[1]['blocks_split'],0)
        self.assertEqual(a[2]['blocks_split'],0)

    def test_auc_and_pairs(self):
        r=display();y=r['y']
        f=create(y,r['block'],2,21,27)
        x=np.random.default_rng(12).integers(-2,3,(3,2,len(y)))
        pos,neg=grid(y)
        out=same_pairs(y,f,x)
        for a in range(3):
            for m in range(2):
                score=x[a,m]
                values=compare(y,x[a])[0]
                self.assertAlmostEqual(values[m],roc_auc_score(y,score))
                sizes=[np.bincount(z)for z in f]
                raw=[];matched=[]
                for i in range(len(pos)):
                    for p in pos[i].ravel():
                        for q in neg[i].ravel():
                            if f[0,p]!=f[0,q]:continue
                            self.assertTrue((f[:,p]==f[:,q]).all())
                            raw.append((score[p]>score[q])+.5*(score[p]==score[q]))
                            if len(set(s[v]for s,v in zip(sizes,f[:,p])))==1:matched.append(raw[-1])
                for row,(n,means)in zip([raw,matched],out):
                    self.assertEqual(n,len(row))
                    self.assertAlmostEqual(means[a,m],np.mean(row))

    def test_credit(self):
        r=display();y=r['y']
        x=np.broadcast_to(y,(2,3,2,len(y))).copy()
        x[1]=0
        w=curves(r,x)
        np.testing.assert_array_equal(w[0],1)
        np.testing.assert_allclose(w[1],1/36)
        x=r['y'].reshape(-1,12)
        r['y'][:12]=np.roll(x[0],1)
        with self.assertRaises(AssertionError):targets(r)


if __name__=='__main__':unittest.main()
