"""Structural availability checks. No empirical trials needed."""
from unittest import TestCase
from pathlib import Path
import csv,inspect
import numpy as np
from blind_transfer import blind,one,privileged
from observer import Observer,ModelBank,component_matrix
from stream_input import STRICT,STEP,packet
from strict_forecast import Strict,MODELS,STRICT as LEGACY
from time_forecast import off

def artificial(seed=836):
    rng=np.random.default_rng(seed)
    amp=rng.lognormal(size=(75,248,6))
    cmd=np.resize([1,2,3,4],75);cmd[50:54]=[3,4,3,4]
    edges=rng.integers(0,5,len(cmd))
    n=rng.integers(5,152,len(cmd));n[51:54]=[34,68,90]
    tags=dict(dataset='Forenzo',task='MIOSA',person=1,visit=1,block=1)
    return tags,amp,cmd,edges,n,25

class UnlabelledInput(TestCase):
    def test_pre_and_future(self):
        meta,x,y,u,n,start=artificial()
        bank=ModelBank()
        np.testing.assert_array_equal(STRICT,LEGACY)
        a=blind(x,y,n,start,bank)
        x[51,STRICT[-1]+1:]=1.;n[51]=100
        x[52:]=np.abs(x[52:]+12.5);n[52:]=20;y[52:]=y[52:]%4+1
        b=blind(x,y,n,start,bank)
        np.testing.assert_array_equal(a[0][51]['Compact'],b[0][51]['Compact'])
        self.assertEqual(a[2],b[2])
        np.testing.assert_array_equal(a[1][:26],b[1][:26])

    def test_censor_all_true_outcomes(self):
        item=artificial()
        before=one(item)[0]
        item[3][:]=0
        after=one(item)[0]
        self.assertTrue(any(a['W']!=b['W'] for a,b in zip(before,after)))
        self.assertTrue(any(np.any(a['Privileged']!=b['Privileged']) for a,b in zip(before,after)))
        for a,b in zip(before,after):
            for k in ('H','Compact','Known','P','Prompt','PromptEEG'):
                np.testing.assert_array_equal(a[k],b[k])
        self.assertEqual(list(inspect.signature(Observer.complete).parameters),['self','y','a'])

    def test_independent_s35(self):
        item=artificial(8361)
        _,a,y,u,n,start=item;bank=ModelBank()
        pred=privileged(item,bank)
        old=Strict('own')
        M=component_matrix('sum',6)
        for j in range(start):
            py,amp=packet(a,y,n,j)
            old.observe(py,u[j],amp@M,True)
        old.counts[:]=0
        for j in range(start,len(y)):
            py,amp=packet(a,y,n,j)
            slot=j-start-24
            if slot>0:
                row=old.features(a[j,:STEP]@M,y[j],3,slot)
                if row is None:self.assertNotIn(j,pred)
                else:
                    axis='y' if py<=2 else 'x'
                    p=bank.probabilities(axis,'Compact',row)
                    np.testing.assert_allclose(pred[j],p,rtol=1e-12,atol=1e-13)
            old.observe(py,u[j],amp@M,False)

    def test_probabilities_against_csv(self):
        path=Path(__file__).resolve().parents[1]/'results/S35/coefficients.csv'
        bank=ModelBank(path)
        with path.open() as f:rows=list(csv.DictReader(f))
        rng=np.random.default_rng(75)
        for model in ['H','Compact','Prompt','PromptEEG']:
            for axis in ['x','y']:
                xs={name:rng.normal() for name in MODELS[model]}
                z=np.zeros(3)
                for row in rows:
                    if row['axis']==axis and row['model']==model:
                        x=1. if row['feature']=='intercept' else xs[row['feature']]
                        z+=(x-float(row['mean']))/float(row['scale'])*np.array([float(row[k]) for k in ['negative','other','positive']])
                p=np.exp(z-z.max());p/=p.sum()
                np.testing.assert_allclose(p,bank.probabilities(axis,model,xs),rtol=1e-12)

    def test_invalid_support(self):
        _,a,y,_,n,_=artificial()
        stream=[packet(a,y,n,i) for i in range(50)]
        with self.assertRaises(ValueError):Observer(stream[:2],stream[25:])
        m=Observer(stream[:25],stream[25:])
        with self.assertRaises(ValueError):m.forecast(y[50],a[50,:19])
        with self.assertRaises(ValueError):m.forecast(y[50],-a[50,:18])
        with self.assertRaises(ValueError):m.complete(3,np.ones((152,6)))
        with self.assertRaises(ValueError):m.complete(3,np.ones((15,2)))
