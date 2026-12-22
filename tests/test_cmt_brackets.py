import unittest,numpy as np,pandas as pd
from cmt_brackets import meanbox,bound,exclusions
class Brackets(unittest.TestCase):
    def test_native(self):
        np.testing.assert_allclose(meanbox(np.arange(6),4),[.5,1,1.5,2.5,3.5,4])
        np.testing.assert_allclose(meanbox(np.arange(5),3),[.5,1,2,3,3.5])
    def test_bounds(self):
        x=pd.DataFrame(dict(person=np.repeat([1,2,3],3),z=[0,1,2]*3,endpoint=[100,90,75,110,100,80,140,120,95],interval_go=.01))
        v=bound(x,True)
        np.testing.assert_allclose(v['lo'],[105,95,77.5,-47.5])
        np.testing.assert_allclose(v['hi'],[135,120,97.5,-17.5])
