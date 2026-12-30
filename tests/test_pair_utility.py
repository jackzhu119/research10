from pathlib import Path
import itertools,sys,unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from pair_utility import compare


class Utilities(unittest.TestCase):
    def test_exhaustive_single(self):
        for t in itertools.product([0,1],repeat=6):
            a,b,c=t[:2],t[2:4],t[4:]
            r=compare(a,[1],b,c)['parts']['all']
            change=0
            for k,x,sgn in [('baseline',b,-1),('current',c,1)]:
                hit=sum(i==j for i,j in zip(a,x))
                self.assertEqual(r[k]['both'],int(hit==2))
                self.assertEqual(r[k]['wrong'],int(hit==0))
                self.assertEqual(r[k]['pattern'],int(hit!=1))
                self.assertEqual(r[k]['signed'],hit-1)
                change+=sgn*int(hit==2)
            self.assertEqual(r['change']['pattern_component']+r['change']['direction_component'],change)

    def test_reassignment(self):
        y=np.array([0,0,1,1,0,1,1,0])
        q=np.array([1,1,1,1,0,1,1],bool)
        a=np.array([[0,1,1,1,0,0,1,1],[1,1,1,0,1,0,0,0]],bool)
        metrics=compare(y,q,a,a)['parts']
        self.assertEqual(metrics['all']['pairs'],6)
        z=[]
        # Independent enumeration of every reassignment, even duplicated hits.
        sets=[[0,1,4],[2,3],[5,6],[7]]
        loc=np.concatenate(sets)
        for seq in itertools.product(*[itertools.permutations(v)for v in sets]):
            idx=np.arange(len(y));idx[loc]=np.concatenate(seq)
            ok=(y==a[:,idx])
            z.append(ok[:,1:]&ok[:,:-1])
        for name,mark in [('all',q),('same',q&~np.diff(y.astype(bool))),('opposite',q&np.diff(y.astype(bool)))]:
            self.assertAlmostEqual(metrics[name]['current']['rematched'],np.array(z)[:,:,mark].mean())

    def test_more_changes_no_signed_gain(self):
        out=compare([0,1,0,1],[1,0,1],[0,0,0,0],[0,1,1,0])
        q=out['parts']['opposite']['change']
        self.assertEqual(q['both'],.5)
        self.assertEqual(q['wrong'],.5)
        self.assertEqual(q['signed'],0.)
        self.assertEqual(q['pattern'],1.)

    def test_invalid_and_empty(self):
        self.assertEqual(compare([0,1],[0],[0,0],[0,1])['parts'],{})
        for x in ([1,2],[0,np.nan],[[0,1]],[0],[0,0,1],['0','1']):
            with self.assertRaises(ValueError):compare([0,0],[1],[0,1],x)
        with self.assertRaises(ValueError):compare([0,0],[1,1],[0,0],[1,1])
