import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'audit'))
from outcome_replay import classify, concordance, pack
from decision_replay import estimates, compare, NAMES


class ReplayTests(unittest.TestCase):
    def test_command_top(self):
        v=np.array([[2.,1.,2.],[3.,3.,3.],[2.,1.,3.]])
        np.testing.assert_equal(classify(v,np.array([0,1,0])),[[1,2],[1,3],[0,1]])
        with self.assertRaises(ValueError):
            classify(v,np.array([-1,0,0]))
        with self.assertRaises(ValueError):
            classify(v*np.nan,np.array([2,1,2]))

    def test_auc(self):
        truth=np.tile([1,1]+[0]*10,(3,1))
        x=np.vstack([truth[0],-truth[0],np.zeros(12)])
        p=np.array([1,5,9,11,7,0,3,6,10,4,2,8])
        np.testing.assert_equal(concordance(x[:,p],truth[:,p]),[[40,40],[0,40],[20,40]])
        with self.assertRaises(ValueError):
            concordance(x,np.zeros_like(truth))

    def test_session_not_pooled(self):
        # Three failures on visit one, one success on visit two for pair A.
        # Pair B has success on both visits.
        v=np.array([[0,40]]*3+[[40,40]]*3)
        base=np.array([[20,40]]*6)
        h=pack(['a']*4+['b']*2,[1,1,1,2,1,2],[0]*6,[v,base,v])
        self.assertEqual(h.shape,(4,10))
        r=dict(units=2,decisions=6,task='x',unit='pair',endpoint='within_12_AUC',stage=469)
        stat, signs=estimates(h,r)
        np.testing.assert_allclose(stat,[.75,.5,.75,.25,0,.5])
        self.assertEqual(signs,(1,0,1.))
        with self.assertRaises(ValueError):
            estimates(h[:-1],dict(r,decisions=5))

    def test_fractions_and_strata(self):
        y=np.array([[1,4],[0,1],[1,2]])
        v=np.array([[1,1]]*3)
        d=pack([32,3,9],[0]*3,[1,2,0],[v,y,v])
        row=dict(units=3,decisions=3,task='Lee_LCD',stage=475,candidates=4,
                 endpoint='command_accuracy',auxiliary='overlap')
        row.update(dict(zip(NAMES,[1,.25,1,.75,.75,.75])))
        self.assertEqual(compare(d,row)['sign_p'],.25)
        with self.assertRaises(ValueError):
            compare(d,dict(row,eeg_only=.5))
        with self.assertRaises(ValueError):
            estimates(d,dict(row,units=2))
        with self.assertRaises(ValueError):
            estimates(d,dict(row,decisions=4))
        for col,value in [(9,0),(4,0),(3,2),(6,5)]:
            bad=d.copy()
            bad[0,col]=value
            with self.assertRaises(ValueError):
                estimates(bad,row)

    def test_degenerate_sign(self):
        h=pack([1,1],[0,0],[0,0],[np.array([[1,2],[0,1]])]*3)
        row=dict(stage=475,units=1,decisions=2,task='x',endpoint='command_accuracy',candidates=2)
        stats, signs=estimates(h,row)
        np.testing.assert_equal(stats,[.25,.25,.25,0,0,0])
        self.assertEqual(signs,(0,0,1.))


if __name__=='__main__':
    unittest.main()
