import unittest
import numpy as np
import pandas as pd
from directional_bins import compare,primary_set,person_means,deployment,validate
from bin_control import physical
from frozen_bin_control import fit


class TestDirections(unittest.TestCase):
    def test_no_side_information(self):
        t=np.arange(12)[None]*25
        t[0,6:]+=50
        d=physical(t[0],128)[None]
        E=np.zeros_like(d)
        r=deployment(d[:,None],E[:,None],d,E,103)
        z=validate(t,r,103)
        np.testing.assert_array_equal(r['outgoing'],z['clock'])
        np.testing.assert_array_equal(r['incoming'],z['clock_in'])
        self.assertEqual(np.unique(r['changed']).tolist(),[52])
        p=np.random.default_rng(5).permutation(12)
        w=d[:,p][:,:,p]
        v=deployment(w[:,None],E[:,None],w,E,103)
        np.testing.assert_array_equal(v['outgoing'][0,0],r['outgoing'][0,0,p])
        with self.assertRaises(ValueError):validate(t[:,::-1],r,103)

    def test_score_sensor_first(self):
        y=(np.arange(12)[None,:]<2)
        q=np.stack([y*1.,-y.astype(float)*10],axis=1)
        self.assertEqual(compare(q,y).item(),.5)
        self.assertEqual(compare(q[:,:1],y).item(),1.)
        self.assertEqual(compare(q*0,y).item(),.5)
        with self.assertRaises(ValueError):compare(q,~y)

    def test_balance(self):
        a=pd.DataFrame(dict(phase=list('aaaab'),unit=[1]*5,session=[1,1,1,2,1],v=[0,0,0,1,1]))
        self.assertAlmostEqual(person_means(a,['v']).iloc[0,0],.75)
        self.assertFalse(primary_set('bi2012','clean_training'))
        self.assertFalse(primary_set('bi2015b','dual'))

    def test_no_crossfold_response_and_rerouting(self):
        rng=np.random.default_rng(482)
        who=np.repeat(np.arange(15),3)
        y=np.stack([rng.permutation(12)<2 for _ in who])
        x=rng.normal(size=(len(y),12,5))
        x[:,:,0]+=y
        z=rng.normal(size=(len(y),12,4))
        u=dict(real=z,perm=0*z,gaussian=z.copy(),clock=z.copy())
        p,t=fit(who,y,x,u)
        edited=y.copy()
        change=t['fold']==0
        edited[change]=np.roll(edited[change],2,axis=1)
        t1,_=fit(who,edited,x,u)
        for key in p:np.testing.assert_array_equal(p[key][change],t1[key][change])
        np.testing.assert_array_equal(p['joint'],p['joint_gaussian'])
        np.testing.assert_array_equal(p['joint'],p['joint_clock'])
        self.assertFalse(p['graph_perm'].any())
