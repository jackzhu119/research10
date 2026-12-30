from datetime import datetime,timedelta
from pathlib import Path
import sys,itertools,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'audit'))
from shu_chronology import timeline


class ClockTest(unittest.TestCase):
    def test_cross_order(self):
        x=datetime(2023,3,7,12)
        for order in itertools.permutations(range(3)):
            t=[x+timedelta(days=j)for j in order]
            res=timeline(t,[u-timedelta(seconds=1)for u in t],[100,200,300])
            self.assertTrue(res['chronological'])
            self.assertEqual([order[j]for j in res['order']],[0,1,2])
            self.assertEqual([a for u,v,a in res['forward']],[True,True])
            self.assertEqual(res['ordinal_forward'],int(order[0]<order[1])+int(order[1]<order[2]))

    def test_clock_conflict(self):
        x=datetime(2023,3,7,12)
        t=[x,x+timedelta(minutes=60),x+timedelta(hours=18)]
        z=timeline(t,t,[300]*3)
        self.assertEqual(z['forward'],[(0,1,False),(1,2,True)])
        for durations,times in [([3700,400,300],t),([300]*3,t[::-1]),([300]*3,[x,x,x])]:
            z=timeline(t,times,durations)
            self.assertFalse(z['chronological'])
            self.assertEqual(z['forward'],[])

    def test_both_axes(self):
        import numpy as np
        from shu_chrono_score import reorder
        z=np.arange(6*6*3*3).reshape(6,6,3,3)
        take=[4,1,3]
        orders=[[2,0,1],[1,2,0],[0,2,1]]
        b=reorder(z,take,orders)
        self.assertEqual(b.shape,(3,3,3,3))
        for i,j,u,v in np.ndindex(b.shape):
            self.assertEqual(b[i,j,u,v],z[take[i],take[j],orders[i][u],orders[j][v]])
        for invalid in [[1,1,3],[-1,1,3],[6,1,3]]:
            with self.assertRaises(ValueError):reorder(z,invalid,orders)
        orders[1][1]=1
        with self.assertRaises(ValueError):reorder(z,take,orders)

    def test_seconds_at_midnight(self):
        x=datetime(2023,3,7,23,53)
        t=[x,x+timedelta(minutes=7),x+timedelta(hours=12)]
        z=timeline(t,[u-timedelta(seconds=1)for u in t],[100]*3)
        self.assertTrue(z['chronological'])
        self.assertEqual(z['forward'],[(0,1,False),(1,2,False)])
