import unittest
import pandas as pd
from replay_orders import period,canonical,entropy,codes,matches
from replay_source import participants

class Replay(unittest.TestCase):
    def test_period(self):
        self.assertEqual(period(()),0)
        self.assertEqual(period((0,1,0)),3)
        self.assertEqual(period('abcdefghijkl'*3),12)
        self.assertEqual(period((2,3)*49),2)
        self.assertEqual(canonical('fgff'),canonical('xyxx'))
        self.assertAlmostEqual(entropy([1,2,1,2]),2.584962500721156)

    def test_split(self):
        p=['sub-'+i+'/eeg/file_events.tsv'for i in ['4','10','4','4','1','2','3']]
        self.assertEqual(participants(p),{'sub-1':'ref','sub-10':'ref','sub-2':'ref','sub-3':'rep','sub-4':'rep'})

    def test_views(self):
        d=pd.DataFrame(dict(value=['1','202','12','23','44','220','boundary']))
        self.assertEqual(codes('on007056','VisualOddball',d)['target'].tolist(),[0,0,1])
        d=pd.DataFrame(dict(trial_type=['start','stimulus','stimulus','stimulus','response'],
                value=['n/a','oddball_with_reponse','standard','noise','response']))
        self.assertEqual(codes('on003061','P300',d)['tone'].tolist(),['oddball','standard','noise'])
        d=pd.DataFrame(dict(trial_type=['120','200','5','300','130','BAD_ACQ_SKIP']))
        self.assertEqual(codes('nm001192','online',d)['sound'].tolist(),[20,5,30])

    def test_other_person(self):
        def row(s,w,g):
            return dict(subject=s,word=w,colors=len(set(w)),gaps=g,n=len(w),period=period(w),
                        pair_bits=1,bag_bits=entropy(w),monotone=1)
        a=[row('1','ab','x'),row('1','ab','x'),row('1','ba','x'),row('1','aa','y')]
        b=[row('2','ab','y'),row('1','ba','x'),row('2','aa','y')]
        m,_=matches(a,b)
        self.assertEqual((m['eligible_runs'],m['hit_runs'],m['hit_people'],m['same_gaps'],m['renamed']),
                         (3,2,1,0,3))

class Units(unittest.TestCase):
    def test_myers(self):
        from replay_units import distance
        import random
        rng=random.Random(282)
        for _ in range(60):
            a=rng.choices('abce',k=rng.randrange(135))
            b=rng.choices('abce',k=rng.randrange(138))
            row=list(range(len(a)+1))
            for j,c in enumerate(b):
                w=[j+1]
                for i,d in enumerate(a):
                    w.append(min(row[i]+int(c!=d),row[i+1]+1,w[-1]+1))
                row=w
            self.assertEqual(distance(a,b),row[-1])
            self.assertEqual(distance(b,a),row[-1])
