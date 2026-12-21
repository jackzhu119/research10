import unittest,sys
import numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'audit'))
from yang_members import key,TOTAL
from yang_signal import decode,rho
import pandas as pd

class TestAlignment(unittest.TestCase):
    def test_physical_labels(self):
        f=Path(__file__).resolve().parents[1]/'catalog'/'yang'
        names=[key(a,p,d,k) for a in TOTAL for p in range(1,TOTAL[a]+1)
               for d in [1,2,3] for k in ['evt','mat']]
        v=pd.concat([pd.read_csv(p) for p in f.glob('*.csv')])
        self.assertEqual(len(names),372)
        self.assertTrue(v.member.is_unique)
        self.assertEqual(len(v),len(names)+6)
        self.assertEqual(len(set(names)-set(v.member)),0)
    def test_signed(self):
        values=[-(1<<23),-255,-1,0,1,128,32000,(1<<23)-1]
        coded=b''.join(int(i).to_bytes(3,'little',signed=True) for i in values)
        np.testing.assert_array_equal(decode(coded),values)
        u=np.arange(7,dtype=float)
        np.testing.assert_allclose(rho(u, np.stack([u*3+6,-u+4])),[1,-1])
