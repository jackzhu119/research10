"""Paired input checks for repeated, coded stimuli. NumPy, no model dependencies.
No label is an input. Group by operational stimulus code only. The reflection
is reversible and cannot be used as an anonymizer or a universal fix.
"""
import numpy as np


def _groups(x, codes):
    a = np.asarray(x)
    c = np.asarray(codes)
    if a.ndim < 2 or not a.size or c.shape != (len(a),):
        raise ValueError('expected one code per nonempty epoch')
    if a.dtype.kind not in 'fiu' or c.dtype.kind not in 'iu' or not np.isfinite(a).all():
        raise ValueError('finite samples and integer routing codes required')
    return np.asarray(a, dtype=np.float64), [np.flatnonzero(c == j) for j in np.unique(c)]


def reflect(x, codes):
    """Reflect repeats of each code about their own mean.

    For a matrix X with r rows of repeats and columns for sensor x time,
    Q = 2 11'/r - I satisfies Q'Q = I and Q1 = 1. Thus (QX)'QX = X'X
    and both code means and within-code covariances are unchanged. Rank
    one and two groups reduce to identity and row exchange respectively.
    """
    a, groups = _groups(x,codes)
    y = np.empty_like(a)
    for i in groups:
        z = a[i]
        y[i] = 2*z.mean(axis=0) - z
    return y


def audit_reflection(x, y, codes):
    """Scale-free checks for a proposed reflection. All errors are maxima over codes.

    With R = Y-QX, the uncentered second moment change in operator norm,
    divided by tr(X'X), is at most ||Q'Q-I|| + 2 rho + rho^2 for
    rho = ||R||_F / ||X||_F. The numeric diagnostics also compare
    the repeat-space Gram matrix and two fixed feature-space probes.
    """
    a, groups = _groups(x,codes)
    b = np.asarray(y,dtype=float)
    if a.shape != b.shape or not np.isfinite(b).all():
        raise ValueError('invalid paired tensor')
    p = int(np.prod(a.shape[1:]))
    probe = np.column_stack((np.ones(p),(-1.)**np.arange(p)))/np.sqrt(p)
    errors = []
    for i in groups:
        A, B = a[i].reshape(len(i),p), b[i].reshape(len(i),p)
        Q = np.full((len(i),len(i)),2./len(i)) - np.eye(len(i))
        norm = np.linalg.norm(A)
        if norm == 0:
            if np.any(B):raise ValueError('changed all-zero code')
            norm = 1.
        residual = np.linalg.norm(B-Q@A)/norm
        eps = np.linalg.norm(Q.T@Q-np.eye(len(i)))
        gram = np.linalg.norm((B@B.T)-Q@(A@A.T)@Q.T)/(norm**2)
        check = np.linalg.norm(B.T@(B@probe) - A.T@(A@probe))/(norm**2)
        mean = np.linalg.norm(B.mean(0)-A.mean(0))*np.sqrt(len(i))/norm
        errors.append([mean, gram, check, eps + 2*residual + residual**2])
    return dict(zip(('relative_mean','repeat_gram','moment_probes','moment_bound'),
                    np.max(errors,axis=0)))


def paired_white(onsets, width, channels, seed):
    """Create two event tensors sharing an i.i.d. Gaussian bank.

    The continuous tensor reuses samples if and only if physical time and
    channel coincide. Gaps longer than width need no additional random
    values. The independent tensor uses each bank entry once. Both are
    shuffled with the same permutation. Use the returned index only to
    reorder routing codes and for validation outside the decoder.
    """
    t = np.asarray(onsets)
    if t.ndim != 1 or not len(t) or t.dtype.kind not in 'iu' or (t < 0).any() or (t >= 2**62).any():
        raise ValueError('nonnegative integer sample ticks required')
    if not all(isinstance(v,(int,np.integer)) and v > 0 for v in (width,channels)):
        raise ValueError('positive dimensions required')
    gaps = np.diff(t.astype(np.int64))
    if np.any(gaps <= 0):
        raise ValueError('onsets must be strictly ordered')
    rng = np.random.default_rng(seed)
    bank = rng.standard_normal((len(t)*width,channels))
    starts = np.r_[0,np.cumsum(np.minimum(gaps,width))]
    order = rng.permutation(len(t))
    tied = bank[starts[order,None]+np.arange(width)]
    independent = bank.reshape(len(t),width,channels)[order]
    return tied, independent, order
