import itertools,sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from command_support import audit,contrasts,report


class SupportTest(unittest.TestCase):
    def test_all_hard_pairs(self):
        h=np.eye(4);p=np.array([0]);q=np.array([1])
        for a,b,i,j in itertools.product(range(4),repeat=4):
            z=contrasts(h[[i,j]],p,q,np.array([a]),np.array([b]))
            self.assertEqual(z['excess'],((i==a)+(j==b)-(j==a)-(i==b))/2)
            self.assertLessEqual(abs(z['excess']),int(a!=b))
            if i==j:self.assertEqual(z['excess'],0)
            if a==i and b==j:self.assertEqual(z['excess'],float(a!=b))

    def test_rotations(self):
        a=np.array([0,0,3,1,3,2,1,2,1,1,2,1])
        n=len(a)//2
        k=4
        board=np.stack([np.roll(np.eye(k),-j,axis=0)for j in a])
        board[:,1,1]=1
        q=report(np.repeat([0,1],n),np.zeros(2*n,int),np.tile(np.arange(n),2),
                 a,board,np.eye(4)[a])
        r=q['position']['means']
        self.assertEqual(r['support'],r['ballot_excess'])
        self.assertEqual(r['first_excess'],r['support'])
        self.assertEqual(q['same_first']['discordant'],0)
        self.assertEqual(q['same_first']['means']['first_excess'],0.)
        values=[(np.roll(a[:n],i)!=np.roll(a[n:],j)).mean()
              for i,j in itertools.product(range(n),repeat=2)]
        self.assertAlmostEqual(r['rotated_support'],np.mean(values))
        raw=np.mean([board[i,f,a[i]]/board[i,f].sum()for f in range(k)for i in range(2*n)])
        self.assertAlmostEqual(r['uniform_row'],raw)

    def test_phase_gap_and_empty(self):
        y=np.array([1,1,0,0,1,0])
        person=['A']*3+['B']*3
        phase=[0,0,1,0,0,1]
        place=[0,1,0,0,2,0]
        board=np.eye(2)[y,None,:]
        r=report(person,phase,place,y,board)
        self.assertEqual(r['position']['records'],4)
        self.assertEqual(r['position']['discordant'],1)
        self.assertEqual(r['position']['means']['rotated_support'],.5)
        self.assertEqual(r['same_first']['records'],2)
        out=report(person,phase,np.arange(6),y,board)
        self.assertIsNone(out['position']['means'])

    def test_script_only_and_relabel(self):
        # Same output at every given slot has zero contrast for any targets.
        q=np.array([0,1,2,0,1,2,0,1,2])
        y=np.array([0,1,2,1,2,0,2,1,0])
        u=np.repeat([0,1,2],3)
        a=np.eye(3)[q,None]
        z=report(u,u*0,q,y,a,np.eye(3)[q])
        self.assertEqual(z['position']['means']['ballot_excess'],0.)
        p=[1,2,0]
        v=report(u,u*0,q,np.argsort(p)[y],a[:,:,p],np.eye(3)[q][:,p])
        self.assertEqual(z,v)

    def test_reject(self):
        a=np.tile(np.eye(3),(4,1,1));u=[0,0,1,1]
        for p,t,y,z,q in [(u,[0]*4,u,a,None),(u,[0,1]*2,[1,1,3,1],a,None),
                   (u,[0,1]*2,u,a,a[:,0]*.8),(u,[0,1]*2,u,a*0,None),
                   (u,[0,1]*2,u,a+np.nan,None),(u,[0,1]*2,u,a,a[:,0]-1)]:
            with self.assertRaises(ValueError):report(p,[0]*4,t,y,z,q)
