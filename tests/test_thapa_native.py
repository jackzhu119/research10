import unittest
import numpy as np
from thapa_native import summaries,parse,signals,CHANNELS,CH
import pandas as pd
class ThapaTest(unittest.TestCase):
    def test_preserve_absent_target(self):
        d=['onset\tduration\ttrial_type\tstim_file','0\tn/a\ttrial_start\t', '12\tn/a\ttrial_end\t',
            '19\tn/a\ttrial_start\t','21\tn/a\tTgt2','31\tn/a\ttrial_end\t\t']
        f,s,e=parse(d)
        self.assertEqual((len(f),s,e),(2,1,1))
        self.assertTrue(np.isnan(f.iloc[0].acc_s))
        self.assertEqual(f.iloc[1].target,2)
        with self.assertRaises(ValueError):parse(d[:-1])
        with self.assertRaises(ValueError):parse(d[:2]+d[3:])
    def test_no_lookahead_and_mat_index(self):
        x=np.zeros((len(CHANNELS),1000));x[0,300:]=2
        m,h=signals(x,250,pd.DataFrame([dict(cue=201,move=301)]))
        np.testing.assert_equal(m[0,2,0],np.zeros(5))
        np.testing.assert_equal(m[0,3,0],np.full(5,2))
        self.assertEqual(m[0,1,0,-1],2)
        y=x.copy()
        y[0,300]=1
        w,_=signals(y,250,pd.DataFrame([dict(cue=201,move=301.25)]))
        self.assertAlmostEqual(w[0,2,0,-1],1/25)
        self.assertEqual(w[0,3,0,0],2)
        x[CHANNELS.index('EOGR')]=2
        self.assertEqual(summaries(x,0,250)[0][CH.index('HEOG'),1],2)
