"""Run python replay.py after extraction. Requires NumPy only.

Counts.npz contains histograms, one per comparison. Columns are local unit,
visit, bootstrap stratum, three pairs of (numerator, denominator) for
auxiliary, EEG and combined, then multiplicity. For choice tasks use top-set
membership divided by top-set size. For within-roster AUC use twice the
number of wins plus ties, divided by twice the positive-negative count.
Rows are unordered within each visit. Unit numbers are local to a comparison.
The bootstrap holds the fitted models fixed. Rows from a shared dataset
are repeated analyses and should not be added as independent samples.
"""
import csv
import hashlib
import math
from pathlib import Path

import numpy as np

NAMES = ('auxiliary_only','eeg_only','combined','combined_minus_eeg',
         'conditional_ci025','conditional_ci975')


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def estimates(a, row):
    n = int(row['units'])
    check(a.ndim == 2 and a.shape[1] == 10 and a.dtype.kind in 'iu', 'count schema')
    a = a.astype(np.int64)
    unit, visit, stratum, frequency = a[:,[0,1,2,9]].T
    num, den = a[:,3:9:2], a[:,4:9:2]
    check(np.all(a >= 0) and np.all(frequency > 0), 'invalid count')
    check(np.array_equal(np.unique(unit), np.arange(n)), 'unit roster')
    check(frequency.sum() == int(row['decisions']), 'decision total')
    check(np.all((den >= 1) & (num <= den)), 'invalid fraction')
    if row['endpoint'] == 'within_12_AUC':
        check(np.all(den == 40) and row['unit'] == 'pair', 'AUC comparisons')
        visits = [0, 1]
    else:
        k = int(row['candidates'])
        check(np.all((num <= 1) & (den <= k)) and np.all(num[den == k] == 1), 'top sets')
        visits = [0]
    values = num / den
    means = np.empty((n,3))
    groups = np.empty(n,dtype=int)
    for i in range(n):
        mask = unit == i
        g = np.unique(stratum[mask])
        check(len(g) == 1 and np.array_equal(np.unique(visit[mask]), visits), 'session roster')
        groups[i] = g[0]
        parts = []
        for v in visits:
            pick = mask & (visit == v)
            parts.append(np.average(values[pick], axis=0, weights=frequency[pick]))
        means[i] = np.mean(parts,axis=0)
    check(len(np.unique(groups)) == (3 if row['task'] == 'Lee_LCD' else 1), 'strata')
    rng = np.random.default_rng(int(row['stage']))
    # Sample participants or pairs, never rows or individual events.
    draw = []
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        draw.append(idx[rng.integers(0,len(idx),size=(10000,len(idx)))])
    effect = means[:,2] - means[:,1]
    boot = np.mean(effect[np.concatenate(draw,axis=1)],axis=1)
    bounds = np.percentile(boot, [2.5,97.5])
    stats = np.r_[means.mean(axis=0),effect.mean(),bounds]
    pos, neg = (int((effect*s > 1.e-12).sum()) for s in (1,-1))
    p = min(1., 2*sum(math.comb(pos+neg,k) for k in range(min(pos,neg)+1)) / 2**(pos+neg))
    return stats, (pos,neg,p)


def compare(a, row):
    obs, (pos,neg,p) = estimates(a,row)
    expected = np.array([float(row[k]) for k in NAMES])
    error = np.abs(expected - obs)
    check(np.all(error < 1.e-9), f"{row['stage']} {row['task']} {row['auxiliary']} errors {error}")
    return dict(stage=row['stage'], task=row['task'], auxiliary=row['auxiliary'],
                statistics=len(error), max_abs_error=float(error.max()), positive=pos,
                negative=neg, tied=int(row['units'])-pos-neg, sign_p=p)


def run(folder):
    files = {'replay.py','Counts.npz','Decisions.csv'}
    for line in (folder/'SHA256.txt').read_text().splitlines():
        digest, name = line.split()
        check(name in files and hashlib.sha256((folder/name).read_bytes()).hexdigest()==digest,
              'missing file or checksum mismatch')
        files.remove(name)
    check(not files,'incomplete manifest')
    with (folder/'Decisions.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    with np.load(folder/'Counts.npz',allow_pickle=False) as data:
        check(len(rows)==19 and set(data.files)=={f'c{i:02d}' for i in range(19)},'comparison roster')
        out = [compare(data[f'c{i:02d}'],r) for i,r in enumerate(rows)]
    print(f"Verified {len(out)} comparisons and {sum(r['statistics'] for r in out)} estimates. "
          f"Max absolute error {max(r['max_abs_error'] for r in out):.3g}")
    return out


if __name__=='__main__':
    run(Path(__file__).resolve().parent)
