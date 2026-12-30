"""S705. A sign-stability check using only the rounded raw classifier.

Scope: round the stored coefficients once, round-to-nearest, all operations
otherwise exact. No error guarantee is made for numerical solvers, EEG, the
true task label, a separately fitted decoder, preprocessing, calibration or
compressed signals. Implementation uses float64 and empirical cross-checks.

Let H be the stored factor and W its unrounded version. With symmetric
positive semidefinite input V and Q=H sqrt(V), D=(W-H) sqrt(V),
||D||_F <= delta = ||radius(H)||_F sqrt(lambda_max(V)).
If u=delta/sigma_min(Q)<1, along Q_s=Q+sD the least singular value is at
least sigma_min(Q)-s delta. For B=Q_s Q_s' the differential of log obeys
  ||d log B||_F <= ||B^(-1/2) dB B^(-1/2)||_F .
Indeed, in the eigenbasis the divided difference of log at x,y is at most
1/sqrt(x*y) by the logarithmic-mean inequality, including x=y. Because
B^(-1/2) Q_s is row orthogonal, the last norm is at most
2 delta/(sigma_min(Q)-s delta). Integrating from 0 to 1 gives -2 log(1-u).
The off-diagonal sqrt(2) in the symmetric features preserves Frobenius norm.
Use this bound on a loaded scatter for the tangent head. For CSP apply the
same scalar bound to each row's log power and the flattened total log power,
then the triangle inequality to their differences. Finally
 |score - stored| <= radius(bias) + ||radius(weights)|| ||stored_features||
       + (||weights_stored||+||radius(weights)||) * feature_error_bound.
A strict gap is required. Unresolved cases keep their predictions but receive
no certificate. No original coefficient, measured rounding residual, target
label, or trial-tuned gate is an input to this calculation.
"""
import numpy as np
from portable_masks import as_names,unpack
from power_state import validate,powers,features
from personal_quiet import tangent,load_cov
from rest_mdm import normalize


def radius(a):
    """Half the larger spacing about a finite binary16/32 grid point.

    For normal |a| in [2^e,2^(e+1)), the larger spacing is 2^(e-m)
    for m explicit fraction bits. At zero/subnormals use the smallest
    normal exponent. Also handles the top finite bin before overflow.
    """
    a=np.asarray(a)
    if a.dtype not in (np.dtype('float16'),np.dtype('float32'))or not np.isfinite(a).all():
        raise ValueError('Use directly rounded finite binary16 or binary32 coefficients')
    info=np.finfo(a.dtype)
    y=np.abs(a.astype(float))
    exponent=np.maximum(info.minexp,np.where(y>0,np.frexp(y)[1]-1,info.minexp))
    return np.ldexp(np.ones_like(y),exponent-info.nmant-1)


def change(delta,lower):
    """Scalar or matrix log-Gram change. Invalid paths are indeterminate."""
    with np.errstate(divide='ignore',invalid='ignore'):
        u=np.asarray(delta)/np.asarray(lower)
        return -2*np.log1p(-np.where((u>=0)&(u<1),u,1.))


def certify(kind,packed,x,sites):
    """Return score, absolute error envelope and stable-sign mask.

    The caller must ensure that 'sites' matches the ordered sites of the
    supplied coefficients. Prefer bank_score() with a checked MaskBank.
    """
    d=len(as_names(sites))-1
    v=normalize(validate(x,d))
    mat,w,b=unpack(kind,d,packed)
    r,rw,rb=unpack(kind,d,radius(packed))
    if kind=='tangent':v=load_cov(v)
    # Antisymmetric components cancel in both exact score functions.
    sym=.5*(v+v.swapaxes(-1,-2))
    eig=np.linalg.eigvalsh(sym)
    scale=np.sqrt(eig[:,-1])
    if kind=='tangent':
        feat=tangent(v,mat)
        error=np.linalg.norm(r)*scale
        a=mat@sym@mat.T
        z=np.linalg.eigvalsh(.5*(a+a.transpose(0,2,1)))
        low=np.sqrt(np.maximum(0.,z[:,0]))
        top=np.sqrt(z[:,-1])+error
        gap=change(error,low)
        # The reference implementation floors tiny eigenvalues. Require
        # that floor to be inactive throughout the perturbation path.
        floor=np.maximum(1.e-12,1.e-7*top**2)
        gap=np.where(low>error+np.sqrt(floor),gap,np.inf)
    else:
        p=powers(v,mat);feat=features(p)
        per=change(scale[:,None]*np.linalg.norm(r,axis=1),np.sqrt(p))
        total=change(scale*np.linalg.norm(r),np.sqrt(p.sum(1)))
        gap=np.linalg.norm(per+total[:,None],axis=1)
    score=feat@w+b
    dw=np.linalg.norm(rw)
    envelope=rb+dw*np.linalg.norm(feat,axis=1)+(np.linalg.norm(w)+dw)*gap
    envelope=np.where((eig[:,0]>=0)&np.isfinite(envelope),envelope,np.inf)
    if not np.isfinite(score).all():raise ArithmeticError('Invalid decoder score')
    return score,envelope,np.abs(score)>envelope


def bank_score(bank,x,sites):
    names=as_names(sites)
    return certify(bank.kind,bank.coefficients(names),x,names)
