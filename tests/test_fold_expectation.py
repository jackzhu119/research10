import itertools,unittest,json
import numpy as np
from fold_expectation import subset,audit
from display_audit import screen


def brute(a,held):
    data=a[~held].T
    templates=np.unique(data,axis=0)
    if held.all():templates=data[:1]
    mat=a[held].T
    points=0
    for t in templates:
        b=mat[(data==t).all(1)]
        best=-1
        for order in itertools.permutations(range(b.shape[1])):
            winners=0
            for j,x in enumerate(order):
                for y in order[:j]:
                    winners+=int(np.count_nonzero((b[:,x]==1)&(b[:,y]==0)))
            best=max(best,winners)
        points+=2*best
    return points


class LabelRisk(unittest.TestCase):
    def test_unbalanced(self):
        rng=np.random.default_rng(640)
        for _ in range(12):
            m=rng.integers(0,2,size=(5,7))
            for bits in range(1,32):
                cut=(np.arange(5)*0+bits)&(1<<np.arange(5))!=0
                x=subset(m,cut)
                self.assertEqual(x['twice'].sum(),brute(m,cut))
                self.assertGreaterEqual(x['twice'].sum(),x['twice_forced'].sum())

    def test_no_forced_is_insufficient(self):
        # Two classes. Every test bit uncertain, but their odds differ by class.
        m=np.array([[0,0,0,1,1,1],[1,1,0,0,0,1],[0,0,1,1,1,0]])
        x=subset(m,np.array([0,1,1],bool))
        self.assertFalse(x['forced'].any())
        self.assertEqual(x['twice'].sum(),8)
        self.assertEqual(x['twice_forced'].sum(),6)

    def test_mask_copy(self):
        a=np.tile(np.eye(5,dtype=np.int32),(2,1))
        x,_=audit(a,np.repeat([0,1],5))
        self.assertEqual(x['optimum'],1)
        self.assertEqual(x['forced'],1)
        z,_=audit(a,np.zeros(10,int))
        self.assertEqual(z['optimum'],.5)
        self.assertEqual(z['forced'],0)
        u,_=audit(a,np.arange(10))
        self.assertIsNone(u['optimum'])
        self.assertEqual(u['keys_without_pairs'],5)

    def test_planner(self):
        d=dict(design=np.tile(np.eye(3),(16,1)),command=np.repeat(np.arange(8),6),
               fold=np.arange(48)%4,onset=np.tile(np.arange(12),4),stream=np.repeat(np.arange(4),12))
        got,fold=screen(d,width=3,folds=4)
        json.dumps(got,allow_nan=False)
        self.assertGreater(got['existing']['crossed_overlaps'],0)
        self.assertEqual(got['proposed']['crossed_overlaps'],0)
        self.assertEqual(got['proposed']['split_commands'],0)
        self.assertEqual(got['proposed']['auc_optimal'],.5)
        self.assertEqual(got['components'],4)
        self.assertEqual(len(np.unique(fold)),4)
        d['unit']=np.repeat(['cap1','cap2'],24)
        small,f=screen(d,width=3,folds=4)
        self.assertIsNone(small['proposed']);self.assertIsNone(f)
        self.assertEqual(small['components'],2)
        with self.assertRaises(ValueError):screen(dict(**d,labels=np.ones(48)),3)
        with self.assertRaises(ValueError):screen(d)


if __name__=='__main__':unittest.main()
