import unittest
import numpy as np
from whole_run_inference import auc,train,infer
from epoch_reassembly import overlaps
from marker_inference import event_fit
from sparse_lags import replay,expected,features,lags,mismatch
from bin_control import fixed_map,baseline,graph,censored
from instruction_positions import blind,visible,decode


class TestWhole(unittest.TestCase):
    def test_exact_index(self):
        rng=np.random.default_rng(541)
        for fs in (128,250,256,500,512):
            _,q,p,_=fixed_map(fs)
            x=rng.integers(-12,13,size=fs*22).astype(float)
            t=np.r_[0,np.cumsum(rng.integers(12,min(210,fs//2),24))]
            v=x[t[:,None]+np.arange(q[-1])]
            for w in (v,v[:,p]):
                a=baseline(w,q[4])
                d=overlaps(a)
                b,f=replay(a,rng.permutation(len(t)))
                self.assertFalse(f)
                i,j=np.nonzero(d)
                np.testing.assert_array_equal(np.column_stack([i,j,d[i,j]]),b)
                if w is v:np.testing.assert_array_equal(expected(t,q[-1]),b)
                np.testing.assert_array_equal(graph(d,q[-1]),features(b,len(t),q[-1]))
                np.testing.assert_array_equal(np.column_stack(censored(d,q[-1])),lags(b,len(t),q[-1]))
                self.assertEqual(mismatch(b,b,q[-1],len(t)),(0,0))

    def test_ambiguity(self):
        a=np.tile(np.arange(100),(3,1))
        b,u=replay(a,np.array([2,1,0]))
        self.assertTrue(u)
        self.assertEqual(len(b),0)
        self.assertFalse(overlaps(a).any())

    def test_auc(self):
        a=np.array([0.,1.,1.,np.pi])
        y=np.array([False,True,False,True])
        self.assertEqual(auc(a,y),.875)
        with self.assertRaises(ValueError):auc(a,np.ones(4,bool))

    def test_same_fit_for_regular_rosters(self):
        rng=np.random.default_rng(393)
        a=rng.normal(size=(25,12,4))
        y=np.stack([rng.permutation(12)<2 for _ in a])
        b=event_fit(a,y)
        c,grad=train(a,y)
        self.assertLess(grad,1e-6)
        np.testing.assert_allclose(b,c,atol=2e-7,rtol=0.)

    def test_exclusion_of_held_labels(self):
        rng=np.random.default_rng(4)
        a=[]
        for i in range(10):
            n=15+i
            z=rng.normal(size=(n,4))
            t=rng.normal(size=(n,2))
            a.append(dict(who=i,Y=rng.permutation(n)<4,post=rng.normal(size=(n,6)),
                 H=dict(recorded=z,permuted=z*0,gaussian=z),reference=t,
                 time=dict(recorded=t,permuted=t*0,gaussian=t)))
        orig=list(infer(a))
        for j in (0,5):a[j]['Y']=np.roll(a[j]['Y'],2)
        now=list(infer(a))
        for u,v in zip(orig,now):
            if u[0]not in (0,5):continue
            for key in u[1]:np.testing.assert_array_equal(u[1][key],v[1][key])

    def test_instruction(self):
        z=np.zeros((5,36));z[:,6:11]=1.
        k=np.tile(np.arange(5),(4,1))
        y=blind(k,z)
        self.assertAlmostEqual(np.diag(y['ordinal']).mean(),1)
        np.testing.assert_allclose(y['ordinal_rerouted'][:,:5],.2)
        np.testing.assert_allclose(y['pool_joint'],y['joint_rerouted'])
        self.assertEqual(decode([5,11]),35)
        code=np.arange(12)
        first,v=visible(code,np.arange(12))
        self.assertEqual(first,0)
        self.assertEqual(v.argmax(),35)
        with self.assertRaises(ValueError):visible(code[1:],np.arange(11))
