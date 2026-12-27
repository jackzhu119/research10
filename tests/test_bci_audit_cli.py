import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from bci_audit_cli import forecast, position_audit, run, split_audit, support


class AuditTests(unittest.TestCase):
    def test_halfopen(self):
        e = support(np.array([100, 89, 121, 100, 100, 101]), 12, np.array(list("BBBBAA")))
        self.assertEqual({(0, 3, 0), (1, 3, 11), (1, 0, 11), (4, 5, 1)}, set(map(tuple, e)))
        self.assertEqual(len(support(np.array([-8, 7, 2]), 5)), 0)

    def test_exhaustive(self):
        r = np.random.default_rng(563)
        for _ in range(100):
            t = r.integers(-400, 400, size=80)
            k = r.integers(4, size=80)
            w = int(r.integers(1, 60))
            e = support(t, w, k)
            a = np.triu((abs(np.subtract.outer(t, t)) < w) & (k[:, None] == k), 1)
            self.assertEqual({tuple(sorted(h)) for h in e[:, :2]}, set(zip(*a.nonzero())))
            self.assertEqual(len(e), a.sum())
            np.testing.assert_array_equal(e[:, 2], t[e[:, 1]]-t[e[:, 0]])

    def test_unit(self):
        data = dict(onset=np.arange(12), stream=np.arange(12)//3, unit=np.arange(12)//2,
                    fold=np.arange(12)%2)
        a, z = split_audit(data, 2, width=2)
        self.assertEqual(a["existing"]["exposed"], 12)
        self.assertEqual(a["existing"]["broken_groups"], 2)
        self.assertEqual(a["proposed"]["crossing"], 0)
        self.assertEqual(a["proposed"]["sizes"], [6, 6])
        self.assertEqual(len(np.unique(z["group"])), 2)
        b, z = split_audit(data, 3, width=2)
        self.assertIsNone(b["proposed"])
        self.assertNotIn("fold", z)

    def test_blind(self):
        rng = np.random.default_rng(42)
        start = 100*np.repeat(np.arange(6), 4)+np.tile(np.arange(4)*12, 6)
        x = rng.normal(size=610)[start[:, None]+np.arange(20)]
        data = dict(windows=(x-x[:, :4].mean(1, keepdims=True)).astype("f4"))
        a, z = split_audit(data, folds=3)
        self.assertEqual(a["groups"], 6)
        self.assertEqual(a["pairs"], 18)
        np.testing.assert_array_equal(z["relative"], start%100)
        self.assertEqual(a["proposed"]["crossing"], 0)
        data["windows"] = np.zeros((6, 9), dtype="f4")
        a, z = split_audit(data, folds=2)
        self.assertEqual(a["informative"], 0)
        self.assertIsNone(a["proposed"])

    def test_risk(self):
        for d, m, k in [(1, 8, 6), (2, 6, 3)]:
            code = np.tile(np.arange(d*m), k)
            t = np.zeros(d, int)
            data = dict(code=code, target=t)
            a, z = forecast(d, m, k, 0, data)
            self.assertAlmostEqual(a["random_rotation"]["rate"], m**-d)
            np.testing.assert_allclose(z["expected"], m**-d)
            a, z = forecast(d, m, k, 1, data)
            b, _ = forecast(d, m, k, data=dict(**data, onset=np.arange(len(code))*64), width=65)
            c, _ = forecast(d, m, k, data=dict(**data, graph=z["graph"]))
            self.assertEqual(a, b)
            self.assertEqual(a, c)
            self.assertAlmostEqual(a["fixed_observed"], z["expected"][0])
        with self.assertRaises(ValueError):
            forecast(1, 4, 3, 5)

    def test_just_design(self):
        a, _ = forecast(1, 8, 7, lag=5)
        self.assertAlmostEqual(a["random_rotation"]["rate"], .384479322764782)
        with self.assertRaises(ValueError):
            forecast(1, 3, 2, lag=1, data=dict(target=np.zeros(1, int)))

    def test_assignment(self):
        t = np.array([0, 1, 1, 2])
        i = np.arange(3)[None, :]
        a = t[:, None] != i
        s = (~a).astype(float)
        r, z = position_audit(dict(target=t, eligible=a, scores=s+10*i))
        self.assertEqual(r["coverage"], 1.)
        self.assertEqual(r["paired"]["assignment"], 1.)
        self.assertEqual(r["paired"]["auc"], .5)
        r, z = position_audit(dict(target=t, eligible=a, scores=s, stratum=t))
        self.assertIsNone(r["paired"])
        self.assertEqual(r["unsupported_strata"], 3)
        self.assertFalse(z["mass"].any())

    def test_roundtrip(self):
        with TemporaryDirectory() as td:
            f, dest = (str(Path(td)/name) for name in ("in.npz", "out.npz"))
            np.savez(f, onset=np.arange(10)*10, fold=np.arange(10)%3)
            args = ["split", "--input", f, "--width", "10", "--out", dest]
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                run(args)
            self.assertEqual(json.loads(out.getvalue())["groups"], 10)
            with np.load(dest, allow_pickle=False) as z:
                self.assertEqual(len(z["fold"]), 10)
            with self.assertRaises(FileExistsError):
                run(args)
            np.savez(f, onset=np.arange(10)*10, target=np.ones(10, int))
            with self.assertRaises(ValueError):
                run(args)
