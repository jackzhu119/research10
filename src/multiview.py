"""Directed moments of a common unknown choice in different views. S292.

Y_s = H_s B_s + a_s b_s(v) h' + N_s. N_s are mean zero and independent
between views conditionally on v and positive a_s. Within-view means
on H_s, noise distributions and correlations are otherwise arbitrary.
After projecting away H_s write u_sv for each unit residualized design
column. The zero column stays zero. Seek a tensor T, Frobenius norm at
most one, separating all D_v = tensor_s u_sv from zero. Projections of
T onto the product residual space preserve feasibility and only reduce
norm. For any independent fixed w, complete contraction of this T with
the product of Y_s w has expectation
     (w'h)^order prod_s (a_s ||M_s b_s(v)||) <T, D_v>.
The marginal distribution of v need not be known. Positive uniform
response is possible iff the product hull excludes zero. Its closest
point normalized is optimal by the projection theorem. Evaluate with
the Schur product Gram and certify by the achieved response and a
matching upper bound. This is a polynomial feature-space separator
combined with cross-view moment factorization. It does not imply a
finite-sample advantage over simple averaging or likelihood methods.

For repeated views with K distinct oriented unit directions an
antipodal pair rules out every odd order. Otherwise some odd order
<=K exists. For each i multiply K-1 linear forms, one per j!=i,
vanishing on direction j and equal to one on i (use the component of
i orthogonal to j and rescale). If necessary multiply by <i,x> once
to get odd degree. Sum over i. Duplicates can be merged. Odd degrees
can then be increased in steps of two via multiplication by ||x||^2.
For a regular odd polygon of size K, lower odd degrees fail by exact
vanishing of their empirical moments (all nonzero Fourier modes have
frequency <K). Re(z^K)=1 on the vertices. This bound can be sharp.
This is an existence result with independent repeated views, not a
recommendation to estimate high-order moments from short time series.
"""
import numpy as np
from dataclasses import dataclass
from hidden_moment import mix

@dataclass(frozen=True)
class Contrast:
    units:tuple
    lengths:tuple
    weights:np.ndarray
    lo:float
    hi:float
    uniform:float
    responses:np.ndarray

    def outputs(self,views):
        """Leading axes of each input index observations within that view."""
        if len(views)!=len(self.units):raise ValueError('order')
        return tuple(u.T@y for u,y in zip(self.units,views,strict=True))
    def scalar(self,views):
        q=self.outputs(views)
        return self.weights@np.prod(np.stack(q),axis=0)
    def cross(self,views):
        if len(self.units)!=2:raise ValueError('bilinear only')
        a,b=self.outputs(views)
        r=(a*self.weights[:,None]).T@b
        return (r+r.T)/2
    def trace(self,views):
        """Trace two of three response indices, average over the free index."""
        if len(self.units)!=3:raise ValueError('trilinear only')
        a,b,c=self.outputs(views)
        return sum((self.weights*(x*y).sum(1))@z for x,y,z in ((a,b,c),(c,a,b),(b,c,a)))/3

def group_residual(B,g):
    y=np.array(B,float,copy=True)
    g=np.asarray(g)
    if g.shape!=(len(y),):raise ValueError('group shape')
    for a in np.unique(g):y[g==a]-=y[g==a].mean(0)
    return y

def gram(unit):
    # Clamp nothing. Any numerical sign ambiguity is exposed by the
    # independently recomputed lower and upper bounds.
    return np.prod(np.stack([x.T@x for x in unit]),axis=0)
def product(views):
    V=[];r=[]
    if not len(views):raise ValueError('views')
    for a in views:
        z=np.asarray(a,float)
        if z.ndim!=2 or not np.isfinite(z).all()or not z.shape[1]:raise ValueError('design')
        n=np.linalg.norm(z,axis=0)
        u=np.divide(z,n,out=np.zeros_like(z),where=n>0)
        r.append(n);V.append(u)
    A=gram(V);K=len(A)
    if any((x==0).any()for x in r):
        p=(np.stack(r)==0).any(0).astype(float)
        p/=p.sum()
    elif np.min(A)<=-1+8*np.finfo(float).eps:
        # Antipodes. The distance obtained by averaging this pair
        # is itself an independently computable dual bound.
        i,j=np.unravel_index(np.argmin(A),A.shape)
        p=np.zeros(K);p[i]=p[j]=.5
    elif np.ptp(A.mean(0))<=8*np.finfo(float).eps:
        p=np.ones(K)/K
    else:p=mix(A)
    if np.any(p<0)or not np.isclose(p.sum(),1):raise ValueError('simplex')
    norm=lambda x:float(np.sqrt(max(0,x@A@x)))
    def coeff(x):
        z=norm(x)
        # Below double precision for squared lengths, certify only
        # the zero separator. Retain the numerical upper bound.
        return x/z if z*z>64*np.finfo(float).eps else 0*x
    w=coeff(p);u=coeff(np.ones(K)/K)
    a=A@w
    lo=a.min();hi=norm(p)
    if hi-lo>2.e-6 or hi+1.e-9<lo:raise ArithmeticError((lo,hi))
    return Contrast(tuple(V),tuple(r),w,float(lo),hi,float((A@u).min()),a)
def spell_parts(order):
    if order==2:return (slice(0,32),slice(36,68))
    if order==3:return (slice(0,20),slice(24,44),slice(48,68))
    raise ValueError('order')
def spell_contrast(B,order):
    size=B.sum(1)
    assert B.shape==(68,32)
    return product([group_residual(B[j],size[j])for j in spell_parts(order)])
