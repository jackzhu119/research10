import numpy as np
import pandas as pd
import unittest
from sensor_increment import streamed,folds,prepare,history
class StrictStacking(unittest.TestCase):
    def test_independent(self):
        df=pd.DataFrame(dict(person=np.repeat([1,2],32),day=np.tile(np.repeat([1,2],16),2),
                    run=np.tile(np.repeat([1,2],8),4),trial=np.tile(np.arange(1,9),8),
                    y=np.tile([0,1,2,3],16),valid=True))
        df.loc[2,'valid']=False
        u=streamed(df)[0].reset_index(drop=True)
        for tr,te in folds(u):
            self.assertEqual(set(u.person[tr]),set(u.person[te]))
            self.assertTrue(u.day[tr].eq(1).all())
            self.assertFalse(set(zip(u.day[tr],u.run[tr]))&set(zip(u.day[te],u.run[te])))
        for pid,tr,te in prepare(u,None):
            self.assertTrue(u.person[tr].ne(pid).all() and u.day[te].gt(1).all())
        a=history(u)
        df.loc[2,'y']=2;df.loc[1,'y']=0
        b=history(streamed(df)[0].reset_index(drop=True))
        np.testing.assert_equal(a,b)
        df.loc[3,'y']=1
        c=history(streamed(df)[0].reset_index(drop=True))
        np.testing.assert_equal(b[:3],c[:3])
        self.assertFalse(np.array_equal(b[3],c[3]))
        np.testing.assert_equal(b[7:],c[7:])
if __name__=='__main__':unittest.main()
