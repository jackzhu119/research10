import unittest
import numpy as np
from memory_law import timeline,predictor,profiles,identify,selected,route,histories,pooled
class TestLaw(unittest.TestCase):
    def setUp(self):
        self.r=np.repeat([1,2,3],80);self.y=np.tile([3,1,2,4,1,2,3,4],30)
        rng=np.random.default_rng(7025)
        self.n=rng.integers(7,63,size=len(self.r))
        self.steps=[rng.normal(size=(i-3,2)) for i in self.n]
        self.t=timeline(self.steps,self.r,self.y,self.n)
    def test_recovery(self):
        ix=np.flatnonzero(self.r==2)
        for ds,L,reset in [('Stieger',351,False),('Wang',537,True)]:
            row=route(ds)
            ref=selected(predictor(self.t,ix,2 if reset else 0,[L]),row)[:,0,:,0]
            err=profiles(self.t,ix,ref,np.ones(2),row)
            agg=np.mean([np.median(x,axis=0) for x in err],axis=0)
            _,length,value=identify(agg)
            self.assertEqual(length,497 if reset else L)
            if reset:self.assertEqual(np.sum(agg[1]==0),1004)
            self.assertAlmostEqual(value,0)
            # Short memory can saturate both initializations late in a run.
            arr=np.mean([x.mean(axis=0) for x in err],axis=0)
            self.assertEqual(identify(arr)[:2],('fresh' if reset else 'carry',L))
    def test_missing_and_future(self):
        ix=np.flatnonzero(self.r==3)
        rows=route('Wang')
        t=histories(self.t,ix,3,'Wang',277,'fresh')
        out,c,b=t['learned']
        self.assertTrue(c[0].all() and not b.any())
        p=self.t[1][ix[0]]
        x=self.t[0][:p];y=self.t[2][:p]
        for j in [0,1]:
            direct=np.mean([np.nanmean(x[y==k][-277:,j]) for k in (1+2*j,2+2*j)])
            self.assertAlmostEqual(out[0,j,0],direct)
        np.testing.assert_allclose(pooled(self.t,ix)[0,:,0],np.concatenate(self.steps[:ix[0]])[-1500:].mean(0))
        self.t[0][p:]+=5000
        s=histories(self.t,ix,3,'Wang',277,'fresh')
        np.testing.assert_allclose(out[0],s['learned'][0][0])
