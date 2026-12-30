import unittest
from unittest.mock import Mock
import numpy as np
from precision_cache import PrecisionCache,rounded_provider
from portable_masks import MaskBank


class TestPrecisionCache(unittest.TestCase):
    def setUp(self):
        self.s=tuple('ABCDEF');self.k=tuple('ABCDE')
        self.x=np.eye(4)/4
        # Four unit filters, rest log fractions fixed. A zero intercept
        # is undecidable after either rounding, so default to the source.
        self.b=np.r_[np.eye(4).ravel(),np.zeros(5)]

    def server(self):
        return MaskBank('csp',self.s,(self.k,),self.b)

    def test_unstable(self):
        source=Mock(side_effect=rounded_provider(self.server()))
        c=PrecisionCache(self.s,self.k,'csp',source)
        self.assertFalse(source.called)
        z=c.step(self.x,self.k)
        self.assertFalse(z.positive)
        self.assertEqual((z.bits,z.bytes_read),(64,len(self.b)*14))
        self.assertEqual(len(c.requests),3)
        self.assertEqual(c.step(self.x,self.k).bytes_read,0)
        self.assertEqual(source.call_count,3)

    def test_stable(self):
        self.b[-1]=1
        c=PrecisionCache(self.s,self.k,'csp',rounded_provider(self.server()))
        with self.assertRaises(ValueError):c.step(self.x,self.k[::-1])
        a=c.step(self.x,self.k)
        self.assertTrue(a.positive)
        self.assertEqual((a.bits,a.bytes_read),(16,len(self.b)*2))
        self.assertEqual(c.step(self.x,self.k).bytes_read,0)
        with self.assertRaises(ValueError):c.step(self.x,self.k[::-1])
        with self.assertRaises(ValueError):c.step(self.x[None],self.k)

    def test_missing_or_double_round(self):
        fail=PrecisionCache(self.s,self.k,'csp',lambda *a:self.b)
        with self.assertRaises(ValueError):fail.step(self.x,self.k)
        with self.assertRaises(ValueError):rounded_provider(self.server().compact())
        self.b[-1]=1e-9
        c=PrecisionCache(self.s,self.k,'csp',rounded_provider(self.server()))
        a=c.step(self.x,self.k)
        self.assertEqual((a.bits,a.bytes_read),(32,len(self.b)*6))
        self.assertTrue(a.positive)


if __name__=='__main__':unittest.main()
