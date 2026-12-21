from dataclasses import replace
import itertools
import unittest
import numpy as np
from device_order import Trace,infer,score
from history_transfer import contact,parameters
from startup_moments import Buffer

class DeviceTest(unittest.TestCase):
    def test_agreement(self):
        rng=np.random.default_rng(115)
        w=100
        b=Buffer(w)
        y=np.array([1,1,2,2,1,2,2,1,1,2,1])
        x=[];positions=[]
        for j,k in enumerate(y):
            a=rng.normal(.8*(-1)**j,1.,47)
            par=parameters(b) if j else [0.,0.]
            side,n=contact(a,par,3.)
            self.assertGreater(n,0)
            a=a[:n];x.append(a)
            p=2047.5+(a*50-par[0]).cumsum()*par[1]*2047.5*.128/3.
            positions.append(p.astype(int))
            b.update(k,a)
        d=Trace(y[:2],x,w,3.,[0.,0.])
        checks={}
        for k in ['T','M','J']:
            a,s=infer(d if k=='T' else replace(d,positions=positions),{()},k)
            r=score(a,s,y[2:-1])
            self.assertEqual(4,r[0]['correct'])
            self.assertEqual(r[-1]['true_order'],1)
            checks[k]=s[-1]
        self.assertEqual(checks['J'],checks['M']&checks['T'])
        bruteforce=set()
        for seq in itertools.product([1,2],repeat=8):
            b=Buffer(w)
            for j,(q,label) in enumerate(zip(x,[1,1,*seq,1],strict=True)):
                if j and contact(q,parameters(b),3.)[1]!=len(q):break
                b.update(label,q)
            else:bruteforce.add(seq)
        self.assertEqual(checks['T'],bruteforce)

    def test_empty(self):
        d=Trace([1,1],[np.zeros(3)]*4,20,2.,[0.,0.])
        a,s=infer(d,{()},'T')
        self.assertTrue((a==.5).all());self.assertEqual([set(),set()],s)
