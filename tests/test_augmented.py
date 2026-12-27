"""Test observation channels, subject-held augmentation and resampling on toy inputs."""
import unittest
from types import SimpleNamespace
import numpy as np
from display_augmentation import combine,pairwise
from display_conventional import predict,cut
from five_codes import votes
from background_replay import graph8
from relative_times import relations
from command_traces import node
from refit_people import stat,remove

class Matched(unittest.TestCase):
    def test_graph_dimension(self):
        rng=np.random.default_rng(536)
        back=rng.normal(size=(30720,8))
        t=np.r_[0,np.cumsum(rng.integers(95,495,59))]
        p=rng.permutation(60)
        x=cut(None,t,'fixation',rng,back)[p]
        e=graph8(x)
        np.testing.assert_array_equal(e,relations(np.concatenate([x,x],2)))
        a=node(e)[p.argsort()]
        dt=np.diff(t)
        np.testing.assert_array_equal(a[:,1],np.r_[np.where(dt<=405,dt,0),0])
        with self.assertRaises(ValueError):graph8(x[:,:,:7])

    def test_ties(self):
        q=np.random.default_rng(61).integers(0,3,(16,12))
        np.testing.assert_array_equal(predict(pairwise(q)),votes(q))

    def test_blind_combination(self):
        rng=np.random.default_rng(466)
        n=55;h=np.arange(n)%5;hold=2;test=h==hold
        code=np.tile(np.arange(12),(n,5))
        M=(code[:,:,None]==np.arange(36)//6)|(code[:,:,None]==6+np.arange(36)%6)
        y=rng.integers(0,36,n)
        Y=M[np.arange(n),:,y]
        c=rng.integers(0,3,(n,3,60,2))
        c[:,:, :,0]%=2
        c[:,2,:,0]=1;c[:,2,:,1]=0
        e=rng.normal(size=(n,12))+Y[:,:12]*1.5
        d=rng.integers(80,130,(n,60))
        a=SimpleNamespace(fold=h,name='toy',people=np.arange(n),membership=M,y=y,Y=Y,C=c)
        p,_=combine(a,hold,e,d,code==11)
        a.y[test]=(a.y[test]+7)%36
        a.Y[test]=~a.Y[test]
        q,_=combine(a,hold,e,d,code==11)
        for key in p:np.testing.assert_array_equal(q[key],p[key])
        for name in ('joint11_neutral','joint12_neutral','joint_hidden_neutral','joint_disjoint'):
            np.testing.assert_array_equal(predict(p['svm']),predict(p[name]))
        trimmed=remove(a,h!=1)
        self.assertEqual(len(trimmed.y),44)
        self.assertEqual(trimmed.name,'toy')

    def test_jackknife(self):
        x=np.random.default_rng(55).normal(size=20)
        projected=(x.sum()-x)/19
        self.assertAlmostEqual(stat(projected),np.std(x,ddof=1)/np.sqrt(20))
        with self.assertRaises(ValueError):stat(projected[:-1])

if __name__=='__main__':unittest.main()
