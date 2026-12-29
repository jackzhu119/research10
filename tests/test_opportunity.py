from itertools import permutations
import unittest
from causal_join import Interval,align
from opportunity import Counts,compare,collapsed


def new(k,t,u=0.,date='1',session='x',domain='a',person='p'):
    return Interval(k,domain,person,date,session,t,t+1,u)


class TimingAndOpportunity(unittest.TestCase):
    def test_order(self):
        rows=[new('m',9),new('early',2,session='b'),new('alt',4,person='z'),new('bad',3,domain='b')]
        for q in permutations(rows):
            a=align(q,[new('t',4)])[0]
            self.assertEqual((a.nominal,a.nominal_status,a.history,a.same_day),('m','future','early','early'))

    def test_no_crossing(self):
        q=[new('x',2,date='0'),new('a',4,.1)]
        a=align(q,[new('t',5)])[0]
        self.assertEqual((a.nominal_status,a.history,a.same_day),('overlap_or_uncertain','x',''))
        a=align([new('a',4)],[new('t',5)])[0]
        self.assertEqual((a.same_day,a.nominal_status),('a','past'))

    def test_ambiguous(self):
        a=align([new('x',2,.3),new('a',2.2)],[new('t',5)])[0]
        self.assertEqual((a.history_status,a.same_day,a.nominal_status),('ambiguous_latest','','ambiguous_id'))

    def test_untracked(self):
        with self.assertRaises(ValueError):align([new('a',1)],[new('a',2)])
        for t in [float('inf'),float('nan')]:
            with self.assertRaises(ValueError):new('a',t)
        with self.assertRaises(ValueError):new('a',2,-.2)

    def test_declines(self):
        a=Counts(6,0,14);b=Counts(12,8,0)
        self.assertEqual(compare(a,b),'reversal')
        self.assertEqual(compare(b,a),'reversal')
        self.assertEqual(compare(a,Counts(0,0,1)),'undefined')
        self.assertIsNone(Counts(0,0,1).rates()['precision'])
        self.assertEqual(compare(a,Counts(3,0,17)),'precision_tie')
        self.assertEqual(compare(a,Counts(6,1,13)),'success_tie')
        self.assertEqual(compare(a,a),'both_tie')
        self.assertEqual(compare(a,Counts(1,4,15)),'same')

    def test_partial_identification(self):
        for n in range(1,21):
            for h in range(n+1):
                s=collapsed(h,n)
                allrates=[Counts(h,n-h-x,x).rates()for x in range(n-h+1)]
                p=[q['precision']for q in allrates if q['precision']is not None]
                self.assertTrue(all(t['success']==s['success']for t in allrates))
                self.assertEqual((min(p),max(p),len(p)<len(allrates)),
                    (s['command_precision_min'],s['command_precision_max'],s['undefined_possible']))

    def test_invalid(self):
        for c in [(0,0,0),(1.,2,1),(3,-1,1),(False,1,1)]:
            with self.assertRaises(ValueError):Counts(*c)
        with self.assertRaises(ValueError):collapsed(5,4)

    def test_emission(self):
        from opportunity import binary_result
        for y in [1,2]:
            for z in [0,1,2]:
                self.assertEqual(binary_result(y,int(y==z),int(z!=0)),z)
        for e in [(1,1,0),(0,0,0),(1,-1,1),(1,0,None),(2,1,2)]:
            with self.assertRaises(ValueError):binary_result(*e)
