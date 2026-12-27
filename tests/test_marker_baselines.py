"""Synthetic checks for calibrated timing, decomposition and assignment controls."""
import sys
import unittest
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'src'),str(root/'audit')]
from marker_inference import sufficient,direction,metrics,features
from marker_views import safe14,schedule
from marker_probes import validate_batch
from peer_intervention import regroup,transport
from common_response import learn,basis,design,overlap,signals
from calibration_checks import response
from duration_assignment import shifted,integer_times,POSITIVES,assignment_summary
from source_duration import schedule_codes
from neighbor_spans import betas
from donor_carrier import draw
from overlap_scores import paired
from appliance_eeg import regularized_direction
from script_transfer import adjust


class MarkerTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(441)
        self.y=POSITIVES

    def test_hidden_flag_erasure(self):
        codes=np.r_[20:26,40:46]
        for z in [0,40]:
            np.testing.assert_array_equal(safe14(codes+z),np.arange(12))
        series=np.zeros((2440,),int)
        idx=np.arange(12)*150+300
        series[idx]=codes
        series[2310]=102
        a=schedule('bi2014',series,512)
        series[idx]+=self.y[17]*40
        b=schedule('bi2014',series,512)
        for x,y in zip(a[:3],b[:3]):np.testing.assert_array_equal(x,y)
        self.assertEqual(a[-1],b[-1])
        self.assertEqual(a[-1]['complete'],1)

    def test_blind_incomplete(self):
        t=np.r_[np.arange(25)*30,1400+np.arange(8)*25]
        E=np.zeros(1700,int);E[t]=1
        x,I,k,info=schedule('bi2012',E,128)
        self.assertEqual((info['remainder'],info['complete']),(9,2))
        self.assertEqual(info['segments'],2)
        np.testing.assert_array_equal(x[I],t[:24].reshape(2,12))

    def test_oas_and_ties(self):
        X=self.rng.normal(size=(36,12,19))
        u=[sufficient(x,y)for x,y in zip(np.array_split(X,5),np.array_split(self.y,5))]
        np.testing.assert_allclose(direction(u),regularized_direction(X,self.y),atol=1e-11)
        for s,auc,recall in [(np.zeros_like(self.y),.5,1/6),(self.y,1.,1.),(~self.y,0.,0.)]:
            q=metrics(s.astype(float),self.y)
            np.testing.assert_allclose(q['auc'],auc)
            np.testing.assert_allclose(q['recall'],recall)
        np.testing.assert_allclose(adjust([.13,.003,.12,.8]),[.36,.012,.36,.8])

    def test_cyclic_regroup(self):
        validate_batch()
        who=np.repeat([0,1,2,3],[24,12,21,8])
        y=np.tile(self.y,(2,1))[:len(who)]
        mask=np.arange(len(y)*12).reshape(len(y),12)
        unrelated=np.roll(y,3,axis=1)
        for mode in ('near','whole'):
            a,use=regroup(who,y,np.random.default_rng(9),mode,True)
            np.testing.assert_array_equal(y.ravel()[a].sum(1),y.sum(1))
            np.testing.assert_array_equal(use,who!=3)
            np.testing.assert_array_equal(mask[~use],a[~use])
            b,_=regroup(who,y,np.random.default_rng(9),mode,False)
            c,_=regroup(who,unrelated,np.random.default_rng(9),mode,False)
            np.testing.assert_array_equal(b,c)
            self.assertTrue((np.diff(np.sort(a[use]//12),axis=1)>0).all())
        X=self.rng.normal(size=(len(y),12,12,4))
        shuffled=mask[::-1,:][:,self.rng.permutation(12)]
        np.testing.assert_allclose(transport(X,mask),transport(X,shuffled),atol=1e-7)

    def test_physical_margins(self):
        n=9000;t=np.arange(200,n-200,40)+self.rng.integers(0,10,215)
        b=self.rng.normal(size=(13,8));X=design(n,t)@b
        H,v=learn(X,t)
        B=b[1:]-b[1:].mean(1,keepdims=True)
        np.testing.assert_allclose(H,basis()@B,atol=2e-10)
        v,tmp,err=overlap(n,t,t,H)
        self.assertLess(err,1e-10)
        np.testing.assert_allclose(v.sum(0)+tmp,signals(X,t),atol=1e-10)
        # An acquisition start transient outside the fitting interval changes
        # the whole-record estimator but not the restricted estimators.
        X[38,2]+=1e7
        variants,q=response(X,t)
        for v in variants.values():np.testing.assert_allclose(v,B,atol=1e-9)
        self.assertGreater(np.max(abs(learn(X,t)[0]-H)),1.)

    def test_duration_controls(self):
        Y=self.y
        t=np.arange(12)*.421875
        for y in Y:
            T,k=shifted(t,y)
            np.testing.assert_array_equal(T[k],t)
            for step,phase in [(1,0.),(2,.375),(2,-.375)]:
                D=integer_times(T,t,step,phase)
                np.testing.assert_allclose(D[k],128*t)
            self.assertTrue(np.allclose(T[:,6],t[6]))
        base=self.rng.normal(size=(36,1,12))
        s=assignment_summary(np.repeat(base,37,axis=1),Y,np.arange(36))
        for k in s:
            for field in ['aligned_minus_random','aligned_minus_equal','moved_minus_chance']:
                np.testing.assert_allclose(s[k][field],0,atol=1e-12)
        G=240.+50*Y[:,:-1]+self.rng.normal(size=(1,11))
        self.assertAlmostEqual(betas(G,Y)['sum_ms'],50)
        shifted_tags=G-50*Y[:,:-1]+25*Y[:,1:]-25*Y[:,:-1]
        self.assertAlmostEqual(betas(shifted_tags,Y)['sum_ms'],0)
        x=np.tile(np.arange(12),64);a=np.array([[1,3]]*8)
        b,p,_=schedule_codes(x,a)
        np.testing.assert_array_equal(np.flatnonzero(p[0]),[1,9])

    def test_matched_endpoint(self):
        y=np.array([1,1,1,0,0,0,0],bool)
        g=np.array([1,2,2,1,1,2,3])
        d=paired(g,y,g)
        self.assertEqual(d['exact'],.5)
        self.assertEqual(d['pairs'],4)
        self.assertEqual(d['neg_in'],3)
        self.assertAlmostEqual(d['independent'],.5)
        self.assertNotIn('exact',paired(g,y,y))

    def test_donor(self):
        X=self.rng.normal(size=(60*128,8))
        gaps=self.rng.integers(24,81,(8,11))/128
        t,post,g,diag=draw(X,gaps,128,self.rng)
        np.testing.assert_equal(t[:,0],t[:,3])
        np.testing.assert_equal(np.diff(t[:,0]),gaps*128)
        self.assertEqual(diag[2,1],0)
        np.testing.assert_allclose(g[:,0],g[:,3])
        np.testing.assert_allclose(np.mean(post**2,axis=(-1,-2)),1.,atol=1e-6)


if __name__=='__main__':unittest.main()
