import unittest
import numpy as np
import pandas as pd
from visit_control import paired,compare_status,metadata,PHASES

class VisitControl(unittest.TestCase):
    def test_paired_weighting(self):
        a=pd.DataFrame(dict(person=[1,1,2,2,2,2,3],session=[1,1,1,1,2,2,1],
                 phase=['a','b','a','b','a','b','a'],score=[.9,.3,.4,.5,.8,.7,1.]))
        v,n=paired(a,'a','b',['score'])
        self.assertEqual(n,3)
        self.assertEqual(len(v),2)
        self.assertAlmostEqual(v.score.mean(),.3)
        with self.assertRaises(ValueError):paired(pd.concat([a,a]),'a','b',['score'])
    def test_scripts(self):
        a=np.eye(12,dtype=bool)[:4]
        v=compare_status([a,a,a[:3],a],[1,1,2,3])
        self.assertEqual(v['across_person_matches'],2)
        self.assertEqual(v['files_with_match'],3)
        self.assertEqual(v['across_person_prefix_matches'],5)
        self.assertEqual(v['distinct'],2)
    def test_complete_visit(self):
        z=pd.DataFrame(dict(person=2,session=3,run=[1,2,3,4],matrix=list('abcd'),phase=PHASES,
            onsets=24,bad_segments=0,complete=2,possible=2,unknown_markers=0,nan_marker=0,nonfinite_samples=0))
        self.assertTrue(metadata(z).intact.all())
        with self.assertRaises(ValueError):metadata(z.iloc[:-1])
        with self.assertRaises(ValueError):metadata(z.assign(matrix='abc'))
        self.assertFalse(metadata(z.assign(onsets=25)).intact.any())
if __name__=='__main__':unittest.main()
