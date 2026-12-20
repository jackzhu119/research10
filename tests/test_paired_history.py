import unittest
import numpy as np
import pandas as pd
from paired_history import paired,groups,compare
class PairedTests(unittest.TestCase):
    def test_only_prior_and_common(self):
        x=pd.DataFrame(dict(person=1,visit=1,axis='UD',part=np.repeat([1,2],75),trial=np.tile(np.arange(75)+1,2)))
        x['cue']=1+x.trial%2
        x['prehistory']=x.trial<=(x.part*12)
        x['correct']=x.part==2
        x['resolved']=True
        a=paired(x).set_index('mask')
        self.assertEqual(a.loc['common_history','slots'],51)
        self.assertTrue(a.pvc.eq(100).all())
        x.loc[(x.part==1)&(x.cue==1),'resolved']=False
        b=paired(x).set_index('mask')
        np.testing.assert_array_equal(a.slots,b.slots)
        self.assertTrue(b.balanced_pvc.isna().all() and b.pvc.eq(100).all())
    def test_disagreement(self):
        a=pd.DataFrame(dict(sheet=['MM','MC','CM'],group=['MM','CM','CM']))
        self.assertEqual(len(groups(a,1,'agreed')[0]),2)
        self.assertEqual(groups(a,1,'file')[0].arm.iloc[1],'CM')
        self.assertEqual(groups(a,1,'workbook')[0].arm.iloc[1],'MM+MC')
    def test_orientation(self):
        self.assertEqual(compare([2,4],[3,5])['estimate'],-1)
