import unittest
import numpy as np
from boundary_forecast import variables
from clock_exit import Epochs

class Tests(unittest.TestCase):
    def test_no_current_or_future_feedback(self):
        rng=np.random.default_rng(76)
        n=np.full(75,80)
        a=Epochs(np.repeat([1,2,3],25),1+np.arange(75)%2,n,
                 [rng.normal(size=(k,1)) for k in n],0,1)
        pre=rng.normal(size=(len(n),3,1))
        def table():return variables(a,pre,('carry','H',750),3,1)[1]
        b=table()
        self.assertTrue(b.sources.eq(2).all())
        self.assertEqual(b.prev.iloc[0],0)
        self.assertEqual(b.prev_length.iloc[0],0)
        for j in range(58,len(n)):
            a.n[j]=73
            a.x[j]=rng.normal(9,1,(73,1))
        pre[59:]=0
        a.command[59:]=1
        c=table()
        np.testing.assert_allclose(b.iloc[:9],c.iloc[:9],rtol=1e-12,atol=1e-12)
        self.assertNotEqual(b.exact.iloc[9],c.exact.iloc[9])
