"""Complete-command cross-validation and a size-matched event control.

Each session is independent. The external test unit is an entire command.
The shuffled row arm is a diagnostic only. Neither helper processes EEG.
"""
from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import comb
import numpy as np


def fold_sizes(commands,folds=5):
    if not (type(commands)==type(folds)==int and commands>=folds>=2):
        raise ValueError('Need at least as many commands as folds')
    q,r=divmod(commands,folds)
    return tuple(q+int(i<r)for i in range(folds))


def expectation(commands,folds=5):
    """A uniformly permuted fold of size h is a uniform h-subset.

    A score per fold and a score per held command have different weights.
    Return the weights on the *mean* of each such held set, not the sum.
    Only for group permutations with fixed command counts, equal weighting
    per command, and an algorithm depending solely on the training set.
    """
    for h,m in Counter(fold_sizes(commands,folds)).items():
        n=comb(commands,h)
        a=Fraction(m,n*folds)
        b=Fraction(m*h,n*commands)
        for held in combinations(range(commands),h):yield held,a,b


def ids(a,n):
    x=np.asarray(a)
    if x.ndim!=1 or len(x)!=n or x.dtype.kind not in 'iuU':raise ValueError('Use aligned string or integer IDs')
    return np.unique(x,return_inverse=True)[1].astype(np.int64)


def allocation(command,seed,folds=5):
    """Group allocation uses command identifiers only. Use unique IDs across runs."""
    c=ids(command,len(command))
    total=len(np.unique(c))
    sizes=fold_sizes(total,folds)
    if type(seed)!=int or not 0<=seed<2**32:raise ValueError('Need one unsigned 32-bit integer seed')
    z=np.random.RandomState(seed).permutation(total)
    g=np.empty(total,dtype=int)
    g[z]=np.repeat(np.arange(folds),sizes)
    return g[c]


def shuffle_control(y,run,grouped,seed):
    """Independently permute within run x role. Preserve every training cell."""
    v=np.asarray(y)
    if v.ndim!=1 or v.dtype.kind not in 'biu'or set(v)!={0,1}:raise ValueError('Two roles required')
    r=ids(run,len(v))
    f=np.asarray(grouped)
    if f.shape!=v.shape or f.dtype.kind not in 'iu'or not np.array_equal(np.unique(f),np.arange(len(np.unique(f))))or f.max()<1:
        raise ValueError('Need sequential fold numbers starting at zero')
    rng=np.random.default_rng(seed)
    out=f.copy()
    cell=r*2+v
    for key in np.unique(cell):
        m=cell==key
        out[m]=rng.permutation(f[m])
        if not np.array_equal(np.bincount(out[m]),np.bincount(f[m])):raise ArithmeticError('Size mismatch')
    return out
