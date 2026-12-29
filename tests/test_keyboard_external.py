"""Deterministic external checks. No private observations or recordings."""
import sys,unittest
from pathlib import Path
import numpy as np
from scipy.stats import f
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'audit'))
from won_step import fit
from keyboard_controls import assign
from keyboard_clocks import splits
from shu_schedule import chance
from shu_readout import success
from keyboard_windows import GRID


def independent(x,y):
    # Rebuild the design matrix on every step. Compare nested model RSS
    # by F test, without sufficient statistics or partial correlations.
    y=2*y.astype(float)-1
    n,d=x.shape
    def rss(active):
        a=np.column_stack([np.ones(n),x[:,active]])
        w=np.linalg.lstsq(a,y,rcond=None)[0]
        return ((y-a@w)**2).sum(),w
    chosen=[]
    for _ in range(4*d):
        now,w=rss(chosen)
        k=len(chosen)
        incoming=[]
        for j in range(d):
            if j in chosen:continue
            new,_=rss(chosen+[j])
            incoming.append((f.sf((now-new)*(n-2-k)/new,1,n-2-k),j))
        if incoming and min(incoming)[0]<.08:
            chosen.append(min(incoming)[1]);continue
        leave=[]
        for j in chosen:
            new,_=rss([v for v in chosen if v!=j])
            leave.append((f.sf((new-now)*(n-1-k)/now,1,n-1-k),j))
        if leave and max(leave)[0]>.1:
            chosen.remove(max(leave)[1]);continue
        v=np.zeros(d)
        v[chosen]=w[1:]
        return v,w[0]
    raise AssertionError('cycle')


class ExternalChecks(unittest.TestCase):
    def test_ols(self):
        rng=np.random.default_rng(624)
        for d in (1,3,8,15):
            for _ in range(5):
                a=rng.normal(size=(156,d))
                a=a+.55*a[:,0,None]+np.arange(d)
                y=(a[:,0]+rng.normal(size=len(a))>.7)
                w,b,m=fit(a,y,True)
                beta,b0=independent(a,y)
                np.testing.assert_allclose(w,beta,atol=2e-12)
                self.assertAlmostEqual(b,b0,places=11)
                self.assertEqual(m['active'],np.count_nonzero(w))

    def test_tie_guard(self):
        ref=np.broadcast_to(GRID,(4,12,36))
        true=np.array([2,8,13,1])
        eeg=np.zeros((4,36));eeg[:,[2,8]]=.5
        eeg[3]=np.eye(36)[8]
        q=assign(np.arange(4),ref,eeg,(ref,true,ref[np.arange(4),:,true]))
        self.assertTrue((q['order']==q['role_at_position']).all())
        self.assertEqual(q['joint'][0,2],1.)
        self.assertEqual(q['joint'][1,8],1.)
        np.testing.assert_array_equal(q['joint'][2:],eeg[2:])
        self.assertFalse(((q['joint']>0)&(eeg==0)).any())

    def test_crossings(self):
        # Overlaps with lag width-1 and exactly adjacent endpoints.
        t=np.array([0,4,8,13,18,19,24])
        links=[(0,1,4),(1,2,4),(4,5,1)]
        g=np.array([0,0,0,1,2,2,3])
        rows,safe=splits(t,5,links,g,36)
        self.assertEqual(safe['physical_pairs'],3)
        self.assertEqual(safe['shared_samples'],0)
        self.assertEqual(safe['crossing'],0)
        folds=np.random.default_rng(36).permutation(len(t))%5
        shared=[len(set(range(t[j],t[j]+5)) & set.union(
            *[set(range(h,h+5))for i,h in enumerate(t)if folds[i]!=folds[j]]))for j in range(len(t))]
        self.assertEqual(sum(shared),rows['shared_samples'])

    def test_script(self):
        rng=np.random.default_rng(635)
        a=rng.choice([-1,1],(5,40))
        b=a.copy();b[0]=0
        m,e,sd,p=chance([(a,b,a.size)],2,1)
        self.assertAlmostEqual(m,.9)
        self.assertAlmostEqual(e,.5+.5*np.mean(a.mean(1)*b.mean(1)))
        self.assertGreater(sd,0.)
        self.assertAlmostEqual(p,1/10001)

    def test_gap(self):
        y=np.array([0,1,0,1,0,0])
        mask=np.array([True,False,False,True,True])
        m=dict(all=mask,opposite=mask&(y[:-1]!=y[1:]),same=mask&(y[:-1]==y[1:]))
        x=np.array([[-3,1,5,7,-2,-5],[1,2,-8,4,-2,4]])
        obs=success(y,m,x)
        self.assertAlmostEqual(obs['opposite'],.75)
        self.assertAlmostEqual(obs['same'],.5)
        self.assertAlmostEqual(obs['all'],4/6)
        self.assertAlmostEqual(obs['ba'],.8125)


if __name__=='__main__':unittest.main()
