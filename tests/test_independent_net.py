"""Architecture-only checks. Torch can be installed separately for S472."""
import unittest
import importlib.util
import numpy as np
from independent_net import down,network

class Network(unittest.TestCase):
    def test_sampling(self):
        for n,s in [(400,500),(409,512)]:
            x=np.random.default_rng(42).normal(size=(97,3,n))
            z=down(x,s)
            self.assertEqual(z.shape,(97,3,103))
            self.assertEqual(z.dtype,np.float32)
            np.testing.assert_array_equal(z[11:21],down(x[11:21],s))

    @unittest.skipUnless(importlib.util.find_spec('torch')is not None,'optional CPU torch')
    def test_independent(self):
        import torch
        torch.set_num_threads(1)
        for c in [31,16]:
            model=network(c)
            model.eval()
            t=torch.randn(13,c,103)
            with torch.inference_mode():
                p=model(t)
                self.assertEqual(tuple(p.shape),(13,2))
                t[2:]=t[2:]*100+13
                q=model(t)
                torch.testing.assert_close(p[:2],q[:2])
            model.train()
            model(t).sum().backward()
            self.assertEqual(len(list(model.parameters())),12)
            for param in model.parameters():self.assertTrue(torch.isfinite(param.grad).all())
            model.project()
            for m,b in [(model.spatial,1.),(model.end,.25)]:
                self.assertLessEqual(float(m.weight.detach().flatten(1).norm(dim=1).max()),b+1.e-6)
if __name__=='__main__':unittest.main()
