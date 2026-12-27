"""Prospective schedule controls. No private files."""
import sys,unittest,itertools
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'src'),str(root/'audit')]
from frozen_schedule import clock,exact_two,rotate,nested_erp,erp_cache
from terminal_observers import clocks,density,individual
from terminal_views import blind_stop
from marker_inference import features,physical_scores,folds_by_subject
import pandas as pd

class HeldControls(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(128)
    def test_source_parity(self):
        g=self.rng.uniform(.10,.35,(12,11))
        a,b=clock(g)
        z=dict(gaps=g,links=np.zeros((12,12,4)))
        np.testing.assert_allclose(a,features('bi2012',z,np.arange(12))['order'])
        np.testing.assert_allclose(b[:,-1],np.log(g).mean(1))
        for bad in [g[:,:10],g*0,-g,g*np.nan]:self.assertRaises(ValueError,clock,bad)
    def test_ties(self):
        allpairs=list(itertools.combinations(range(12),2))
        y=np.zeros((66,12),bool)
        for i,(l,r)in enumerate(allpairs):y[i,l]=y[i,r]=1
        for k in range(8):
            x=self.rng.integers(0,k+1,size=12).astype(float)
            q=exact_two(np.tile(x,(66,1)),y)
            self.assertAlmostEqual(q.sum(),1.)
        self.assertAlmostEqual(exact_two(np.zeros((66,12)),y)[0],1/66)
        self.assertAlmostEqual(physical_scores(np.zeros((1,12)),y[5:6])['pair'][0],1/36)
    def test_boundaries(self):
        t=np.arange(25)*5+2
        jr=np.arange(24).reshape(2,12)
        u=blind_stop(t,jr,np.array([58,123]))
        np.testing.assert_array_equal(u['has_stop'],[True,False])
        np.testing.assert_array_equal(u['stop'],[58,-1])
        u=blind_stop(t,jr,np.array([],dtype=int))
        self.assertFalse(u['has_stop'].any())
    def test_ordinal_shift(self):
        src=np.array([1,3,2,3,4,1,2])
        idx=rotate(src)
        np.testing.assert_array_equal(idx,[5,3,6,1,4,0,2])
    def test_density(self):
        a=np.array([1,1,1,2]);y=np.array([0,0,1,1],bool)
        s=density(a,y,np.array([0,1,2,4]))
        np.testing.assert_allclose(s,[0,np.log(2/3),np.log(2),0])
        x=self.rng.integers(15,98,(20,12))
        Y=self.rng.random(x.shape)>.6
        train=np.arange(12);test=np.arange(12,20)
        base=clocks(x,Y,train,test)
        Y[test]=~Y[test]
        b=clocks(x,Y,train,test)
        np.testing.assert_allclose(b,base)
        x[:,11]+=10
        c=clocks(x,Y,train,test)
        np.testing.assert_allclose(c[0],base[0])
        np.testing.assert_allclose(c[1],base[1])
    def test_nested(self):
        m=np.repeat(np.arange(12),5);h=folds_by_subject(m)
        x=self.rng.normal(size=(len(m),12,15))
        y=self.rng.random(x.shape[:2])<.2
        a=nested_erp(x,h,erp_cache(x,y,h),2)
        y[h==2]=~y[h==2]
        b=nested_erp(x,h,erp_cache(x,y,h),2)
        np.testing.assert_allclose(a,b)
    def test_device_cross(self):
        who=np.repeat(np.arange(10),6);n=len(who)
        dev=np.arange(n)%2
        x=self.rng.normal(size=(n,12,10))
        g=self.rng.integers(48,130,size=(n,12))
        y=np.zeros((n,12),bool)
        for j in [0,6]:y[np.arange(n),self.rng.integers(0,6,n)+j]=1
        z=dict(labels=y,post=x,gaps=g[:,:11]/512,clean=np.tile(np.arange(12),(n,1)),links=self.rng.normal(size=(n,12,4)))
        m=pd.DataFrame(dict(source=2*who+dev,index=(np.arange(n)%6)//2,person=who))
        ix=np.flatnonzero(dev==1)
        def run():return individual(None,m,z,g[:,11],np.flatnonzero(dev==0),ix)[0]
        a=run()
        y[ix]=np.roll(y[ix],1,axis=1)
        b=run()
        for k in a:np.testing.assert_allclose(a[k],b[k])
        y[who==0]=np.roll(y[who==0],2,axis=1)
        c=run()
        for k in a:np.testing.assert_allclose(c[k][who[ix]==0],b[k][who[ix]==0])

if __name__=='__main__':unittest.main()
