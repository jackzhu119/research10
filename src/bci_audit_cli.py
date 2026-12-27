"""Offline audits of BCI design and train-test reuse. NumPy + SciPy only.

All I/O is local. Use one recording at a time for unlabelled waveforms.
Exported row keys, times and fold assignments may be sensitive. The public
summary never includes row identifiers. For input schemas use --help.
"""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from random_rotations import predict
from paired_assignment import couple
from reciprocal_mass import plan
from safe_epochs import allocate, audit, group
from simultaneous import opportunity
from waveform_overlap import compatible, partition
from varying_overlap import varying


def labels(a, n):
    a = np.asarray(a)
    if a.shape != (n,) or a.dtype.kind not in "uiU":
        raise ValueError("one integer or Unicode key per observation")
    return a


def support(onset, width, stream=None):
    """Physical overlap of half-open intervals. Same onset counts as overlap."""
    start = np.asarray(onset)
    if start.ndim != 1 or start.dtype.kind not in "ui" or not len(start):
        raise ValueError("nonempty onset vector in integer samples")
    if not isinstance(width, (int, np.integer)) or not 1 <= width <= 2**60:
        raise ValueError("width in samples required")
    if start.max() > 2**61 or start.min() < -2**61:
        raise ValueError("use relative sample indices")
    start = start.astype(np.int64)
    n = len(start)
    sid = np.zeros(n, int) if stream is None else labels(stream, n)
    ordered = np.lexsort((start, sid))
    t = start[ordered]
    edges = []
    for idx in np.split(np.arange(n), np.flatnonzero(sid[ordered][1:] != sid[ordered][:-1])+1):
        for i, last in zip(idx, np.searchsorted(t[idx], t[idx]+width, side="left")+idx[0]):
            if i+1 < last:
                j = np.arange(i+1, last)
                edges.append(np.column_stack((np.full(len(j), ordered[i]), ordered[j], t[j]-t[i])))
    return np.vstack(edges) if edges else np.empty((0, 3), np.int64)


def _pairs(links):
    return np.unique(np.sort(links[:, :2], axis=1), axis=0)


def _unite(component, keys):
    n = len(component)
    if keys is None:
        return component
    _, k = np.unique(labels(keys, n), return_inverse=True)
    c = np.unique(component, return_inverse=True)[1].ravel()
    k = k.ravel() + c.max()+1
    return group(int(k.max())+1, np.column_stack([c, k]))[c]


def _broken(c, p):
    # Number of components distributed across multiple held folds.
    _, i = np.unique(c, return_inverse=True)
    _, j = np.unique(p, return_inverse=True)
    a = np.full(i.max()+1, len(p), int)
    b = np.full(i.max()+1, -1, int)
    np.minimum.at(a, i.ravel(), j.ravel())
    np.maximum.at(b, i.ravel(), j.ravel())
    return int(np.sum(a != b))


def split_audit(data, folds=5, seed=0, width=None):
    """No targets. Keep the full compatibility graph for conservative grouping.

    The informative graph is for reconstruction. It removes flat coincidences.
    A known source ID joins all rows with this ID, across inferred components.
    """
    if not isinstance(folds, (int, np.integer)) or folds < 2:
        raise ValueError("two or more folds")
    if ("windows" in data) == ("onset" in data):
        raise ValueError("supply exactly one of windows or onset")
    arrays = {}
    if "windows" in data:
        if "stream" in data or width is not None:
            raise ValueError("use one wave bag per recording, without stream or width")
        x = data["windows"]
        n = len(x)
        if n < 2:
            raise ValueError("at least two epochs")
        edges = compatible(x)
        good = varying(x[:, :, None], edges)
        c, t = partition(n, good)
        arrays.update(informative=good, component=c, relative=t)
        info = dict(source="compatible float32 suffix/prefix, at least four shared samples",
                    informative=len(good), recovered_groups=len(np.unique(c)),
                    inconsistent_rows=int(np.sum(t < 0)),
                    warning="A match is a candidate. No detected reuse does not establish independence.")
    else:
        n = len(data["onset"])
        if n < 2:
            raise ValueError("at least two epochs")
        edges = support(data["onset"], width, data.get("stream"))
        info = dict(source="provided half-open sample intervals", width=int(width),
                    warning="Include filter support and longer dependencies separately.")
    pairs = _pairs(edges)
    g = _unite(group(n, pairs), data.get("unit"))
    arrays.update(edges=edges, group=g)
    info.update(rows=n, candidates=len(edges), pairs=len(pairs), groups=len(np.unique(g)),
                largest=int(np.unique(g, return_counts=True)[1].max()))
    if "fold" in data:
        p = labels(data["fold"], n)
        info["existing"] = dict(**audit(p, pairs), broken_groups=_broken(g, p))
    if info["groups"] < folds:
        info["proposed"] = None
        info["reason"] = "fewer groups than requested folds, no split issued"
    else:
        fold = allocate(g, folds, seed)
        stats = dict(**audit(fold, pairs), broken_groups=_broken(g, fold))
        if stats["crossing"] or stats["broken_groups"]:
            raise ArithmeticError("split failed")
        info["proposed"] = dict(**stats, sizes=np.bincount(fold).tolist())
        arrays.update(fold=fold)
    return info, arrays


def forecast(axes, choices, rounds, lag=None, data=None, width=None):
    """Estimate expected single-panel success of the no-positive-neighbor rule."""
    if any(not isinstance(x, (int, np.integer)) for x in (axes, choices, rounds)):
        raise ValueError("integer design dimensions")
    b = axes*choices
    if axes not in (1, 2) or choices < 2 or b > 16 or rounds < 1:
        raise ValueError("1 or 2 axes, >=2 levels, <=16 flashes per round, >=1 round")
    data = {} if data is None else data
    n = b*rounds
    if sum([lag is not None, "onset" in data, "graph" in data]) != 1:
        raise ValueError("supply one of --lag, onset or graph")
    if width is not None and "onset" not in data:
        raise ValueError("width requires onset")
    if "graph" in data:
        g = data["graph"]
        if g.shape != (n, n):
            raise ValueError("wrong graph dimensions")
    else:
        if lag is not None:
            if not isinstance(lag, (int, np.integer)) or lag < 0:
                raise ValueError("lag is the largest nonnegative overlapping step")
            g = np.abs(np.subtract.outer(np.arange(n), np.arange(n))) <= lag
            np.fill_diagonal(g, False)
        else:
            t = data["onset"]
            if t.shape != (n,) or np.any(t[1:] < t[:-1]):
                raise ValueError("chronological onsets required for one command")
            e = support(t, width)
            g = np.zeros((n, n), bool)
            i, j = e[:, :2].T
            g[i, j] = g[j, i] = True
    stats = predict(axes, choices, g)
    out = dict(axes=axes, choices=choices, rounds=rounds, contacts=int(g.sum()//2),
               random_rotation=stats, warning="Artificial resplit. All unheld occurrences have "
               "training labels. One held exposure per flash ID. Fractional ties. Not EEG accuracy.")
    arrays = {"graph": g}
    if "code" in data:
        z = data["code"]
        if z.dtype.kind not in "iu" or z.shape != (n,) or np.any(z < 0) or np.any(z >= b):
            raise ValueError("code must index the flash, axis*choices + option")
        if not np.all(np.bincount(z.astype(int), minlength=b) == rounds):
            raise ValueError("each code must have exactly rounds occurrences")
        ix = np.stack([np.flatnonzero(z == j) for j in range(b)]).reshape(axes, choices, rounds)
        answers = np.asarray(list(product(range(choices), repeat=axes)))
        rates = np.array([opportunity(ix, y, 1, g) for y in answers])
        out.update(fixed_uniform=float(rates.mean()), fixed_min=float(rates.min()),
                   fixed_max=float(rates.max()))
        arrays.update(targets=answers, expected=rates)
        if "target" in data:
            out["fixed_observed"] = opportunity(ix, data["target"], 1, g)
    elif "target" in data:
        raise ValueError("target requires code")
    return out, arrays


def position_audit(data):
    """Freeze scores before supplying targets. Fit design mass without scores."""
    t = data["target"]
    n = len(t)
    a = data["eligible"]
    if not n:
        raise ValueError("empty")
    s = data.get("scores")
    if s is not None and (s.shape != a.shape or s.dtype.kind not in "fiu"):
        raise ValueError("scores array must match eligible")
    strata = labels(data.get("stratum", np.zeros(n, int)), n)
    mass = np.zeros_like(a, dtype=float)
    accum = dict(auc=0., assignment=0., tied=0.)
    kept = empty = 0
    for key in np.unique(strata):
        rows = np.flatnonzero(strata == key)
        w, witness = plan(t[rows], a[rows])
        r = witness["retained"]
        mass[rows] = w
        if not r:
            empty += 1
            continue
        kept += r
        if s is not None:
            p = couple(t[rows], w)
            z = p.evaluate(s[rows])
            for field in accum:
                accum[field] += r*z[field]
    summary = dict(total=n, retained=kept, coverage=kept/n, strata=len(np.unique(strata)),
                   unsupported_strata=empty,
                   warning="Offline paired target contrast. Not single-command accuracy. "
                   "Static additive offsets cancel only in the paired margins.")
    if s is not None:
        summary["paired"] = {k: v/kept for k, v in accum.items()} if kept else None
    return summary, dict(mass=mass)


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    s = sub.add_parser("split", help="audit or generate recording-aware folds",
        description="NPZ with windows [n,width] float32 or onset [n] integer samples. "
        "Optional fold [n], unit [n] for coarser groups, stream [n] for onset only.")
    s.add_argument("--width", type=int)
    s.add_argument("--folds", type=int, default=5)
    s.add_argument("--seed", type=int, default=0)
    d = sub.add_parser("risk", help="exact conditional design forecast",
        description="One command. Set lag in event steps or supply graph [n,n] boolean or "
        "onset [n] in samples and width. Optional code [n] and target [axes], zero-based.")
    for key in ("axes", "choices", "rounds"):
        d.add_argument("--"+key, type=int, required=True)
    d.add_argument("--lag", type=int)
    d.add_argument("--width", type=int)
    p = sub.add_parser("position", help="support and paired contrasts",
        description="target [n] integer, eligible [n,states] boolean negatives, "
        "optional scores [n,states] and stratum [n]. One row per command.")
    keys = dict(split={"windows", "onset", "stream", "unit", "fold"},
                risk={"onset", "graph", "code", "target"},
                position={"target", "eligible", "scores", "stratum"})
    for cmd in (s, d, p):
        cmd.add_argument("--input", type=Path, required=cmd is not d)
        cmd.add_argument("--out", type=Path, help="optional private NPZ, must not exist")
    args = parser.parse_args(argv)
    data = {}
    if args.input is not None:
        with np.load(args.input, allow_pickle=False) as f:
            if not isinstance(f, np.lib.npyio.NpzFile):
                raise ValueError("NPZ required")
            extra = set(f.files)-keys[args.action]
            if extra:
                raise ValueError("unexpected keys for this command; export only required arrays")
            data = {k: f[k] for k in f.files}
    if args.action == "split":
        out, arrays = split_audit(data, args.folds, args.seed, args.width)
    elif args.action == "risk":
        out, arrays = forecast(args.axes, args.choices, args.rounds, args.lag, data, args.width)
    else:
        out, arrays = position_audit(data)
    if args.out:
        with args.out.open("xb") as f:
            np.savez_compressed(f, **arrays)
    print(json.dumps(out, allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    run()
