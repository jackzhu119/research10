import unittest
import pandas as pd
import numpy as np
from cadence_external import evaluate
from cadence_blind import poolsteps,call,control
from interval_integral import predict


class External(unittest.TestCase):
    def test_donor(self):
        table=pd.DataFrame(dict(tag=['a','a','a','a'],person=[1,1,2,3],file=list('abcd')))
        clocks={k:np.arange(40)*d for k,d in zip('abcd',[124,111,20,28])}
        c=poolsteps(table,clocks)
        self.assertEqual(c['a',1],24)
        clocks['a']*=200
        self.assertEqual(poolsteps(table,clocks)['a',1],24)
        with self.assertRaises(ValueError):poolsteps(table.iloc[:2],clocks)

    def test_exact_and_abstain(self):
        t=np.arange(10)*25
        perm=np.array([4,9,1,6,5,3,7,0,2,8])
        W,D=control(t,perm,250,4,np.random.default_rng(1))
        M=np.stack([np.array([True,False,True,False])]*10)
        grid=np.ceil(np.arange(-4,13)*12.5).astype(int)
        z=evaluate(call(W,grid,25,'integral'),perm,M,2)
        self.assertEqual((z['right'],z['exact'],z['choice']),(9,1,.5))
        u=evaluate(call(D,grid,90,'integral'),perm,M,2)
        self.assertEqual((u['available'],u['exact'],u['choice']),(0,0,.25))

    def test_independent_first_and_order(self):
        M=np.eye(4,dtype=bool)
        a=np.array([0,0,1,2,3,1,2,3,4])
        z=evaluate(a,np.array([0,3,1,2]),M,0)
        self.assertEqual((z['choice'],z['origin'],z['exact'],z['right']),(1,1,0,1))
        z=evaluate(a,np.arange(4),M,3)
        self.assertEqual((z['choice'],z['exact']),(0,1))

if __name__=='__main__':unittest.main()
