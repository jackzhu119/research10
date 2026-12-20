from unittest import TestCase
import tempfile
from pathlib import Path
import numpy as np
from test_observer import artificial
from trial_risk import CATEGORY,ORDER,FiveWay,CLASSES,FEATURES,load_coefficients,probabilities
from self_fit import block,assemble,parameters,observe,measure
from stream_input import STRICT,STEP,packet

class NoEndpointLearning(TestCase):
    def test_outcome_meaning(self):
        for y in range(1,5):
            self.assertEqual(CATEGORY[y-1,0],0)
            self.assertEqual(CATEGORY[y-1,y],1)
            for u in range(1,5):
                self.assertEqual(ORDER[y-1,CATEGORY[y-1,u]],u)
                if (u<=2)!=(y<=2):self.assertEqual(CATEGORY[y-1,u],3+u%2)
                elif u!=y:self.assertEqual(CATEGORY[y-1,u],2)
    def test_chronology_features(self):
        _,a,y,_,n,w=artificial(192)
        s=observe(a,y,n,w)
        self.assertEqual(s[0]['previous_timeout']+s[0]['duration']+s[0]['same_axis'],0)
        a[50,STRICT[-1]+1:]=4.;n[50]=151
        a[51:]+=25;y[51:]=4
        t=observe(a,y,n,w)
        for k in FEATURES['Full']:self.assertEqual(s[0][k],t[0][k])
        self.assertEqual(t[0]['reconstructed'],0)
        self.assertEqual(t[1]['previous_timeout'],1)
    def test_ties(self):
        _,a,y,_,n,w=artificial(210)
        n[25:50]=151
        seq=[packet(a,y,n,i) for i in range(50)]
        trial=FiveWay(seq[:25],seq[25:])
        self.assertEqual(len(trial.states),42)
        self.assertEqual(len(trial.inputs(y[50],a[50,STRICT])),42)
    def test_fit_and_replay_without_outcomes(self):
        inputs=[]
        for i in range(6):
            item=artificial(840+i)
            item[0]['person']=i+1;item[4][51]=151
            inputs.append(item)
        def d():return assemble(map(block,inputs))
        a=d()
        for item in inputs:item[3][:]=(item[3]+1)%5
        b=d()
        np.testing.assert_array_equal(a[[*FEATURES['Full'],'reconstructed']],b[[*FEATURES['Full'],'reconstructed']])
        self.assertFalse((a.actual==b.actual).any())
        with tempfile.TemporaryDirectory() as loc:
            p=parameters(a,a,Path(loc))
            q=parameters(b,b,Path(loc))
            for k in FEATURES:np.testing.assert_array_equal(p[k],q[k])
            self.assertGreater(np.max(abs(p['Measured']-q['Measured'])),0.01)
            _,x,y,u,n,w=inputs[0]
            seq=[packet(x,y,n,i) for i in range(75)]
            coef=load_coefficients(Path(loc)/'coefficients.csv')
            rule=FiveWay(seq[:25],seq[25:50],coef)
            for j in range(50,75):
                prediction=rule.predict(y[j],x[j,STRICT])
                np.testing.assert_allclose(list(prediction.values()),p['Full'][j-50],rtol=1e-11)
                rule.complete(*seq[j])
    def test_losses(self):
        rng=np.random.default_rng(2026)
        p=rng.dirichlet(np.ones(5),500)
        y=np.arange(500)%5
        m=measure(p,y)
        np.testing.assert_allclose(m['timeout']+m['axis']+m['same']+m['side'],m['loss'])
        np.testing.assert_allclose(m['hit_loss'],-1000*np.log(np.where(y==1,p[:,1],1-p[:,1])))
