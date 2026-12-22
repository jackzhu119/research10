"""Minimum-energy estimation of short coordinates of a longer bandpass.

N >= n, A=F C where C selects an n-sample crop and F has orthonormal
real short DFT rows. Neither DC nor unpaired Nyquist is observed or
requested. The target is A P x, P the N-sample long-band projector.
For RMS-normalized coordinates divide both observation and target by
sqrt(n). A DC shift of x changes neither. Work on the quotient by DC.

Let H=(D^T D)^+, D the *long circular* first difference. Since H and P
commute, V=A H A^T and G=A P H A^T=A P H P A^T. In energy coordinates
an observation z=A x fixes the minimum-energy component H A^T V^-1 z.
All other choices add an energy-orthogonal element in ker A. The energy
cost of the fixed component is z^T V^-1 z. For a ball with residual
budget r^2, the exact target set around Mz, M=G V^-1, is an ellipsoid
of shape S = G - G V^-1 G times r^2, by projecting that kernel ball.
The center minimizes the largest Euclidean distance on this fiber, by
symmetry. Radius r*sqrt(lambda_max(S)) is attained. No assumption that
errors from this estimator are individually smaller than a comparator.

Closed V. The covariance kernel on long differences is I-11^T/N.
Making the crop circular pools N-n+1 long differences into one, leaving
the rest unchanged. On the zero-mean short subspace the compressed form
is I + n(N-n)/N * e0 e0^T. Undoing the short circular differences gives
D_n^+ e0 = -ramp/n, hence diag(1/(4 sin(pi k/n)^2)) plus precisely
(N-n)/(nN) times the outer product of F ramp.

For full-crop prediction the missing exterior minimizing squared first
differences is the linear bridge between the last and first observed
samples through the missing gap. This differs from subtracting a line
within the observed crop. Conditional error uses the Dirichlet inverse
on the unobserved path. All these are special cases of classical Hilbert
optimal recovery. Sharpness refers to a stated roughness ball only.
"""
from functools import lru_cache
from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve_banded

def atoms(n,fs,lo,hi):
    k=np.flatnonzero((np.arange(n//2+1)*fs>=lo*n)&(np.arange(n//2+1)*fs<hi*n))
    if not len(k)or k.min()<=0 or 2*k.max()>=n:raise ValueError('use paired non-DC modes')
    theta=2*np.pi*k[:,None]*np.arange(n)/n
    F=np.sqrt(2/n)*np.concatenate([np.cos(theta),-np.sin(theta)])
    return F,k
def real(x):
    return np.concatenate([x.real,x.imag],-1)
def square(x):
    return np.sum(x*x,axis=-1)
def quadratic(x,C):
    return np.sum((x@C)*x,axis=-1)
def psd(S):
    s=(S+S.T)/2
    if np.linalg.eigvalsh(s).min() < -1.e-9*max(1,np.linalg.norm(s,2)):
        raise ArithmeticError('indefinite shape')
    return s
@dataclass(frozen=True)
class Solution:
    F:np.ndarray
    A:np.ndarray
    B:np.ndarray
    V:np.ndarray
    G:np.ndarray
    U:np.ndarray
    Q:np.ndarray
    M:np.ndarray
    S:np.ndarray
    white:np.ndarray
    bridge:np.ndarray
    gap_shape:np.ndarray
    l:int
    @property
    def n(self):return self.F.shape[1]
    @property
    def N(self):return self.A.shape[1]
    def band_budget(self,z,r2):
        """Residual squared first-difference budget for an RMS observation z."""
        V_inv=np.linalg.inv(self.V)
        return r2-self.n*quadratic(z,V_inv)
    def full_budget(self,c,r2):
        r0=square(np.diff(c,axis=-1))+(c[...,0]-c[...,-1])**2/(self.N-self.n+1)
        return r2-r0
    def score_margin(self,u,other,budget,full=False):
        """Worst residual advantage over 'other' for the minimax center u.
        A positive return guarantees smaller squared loss on every completion.
        Inputs in RMS units and physical sum-of-squares roughness budget.
        """
        d=other-u
        var=quadratic(d,self.gap_shape if full else self.S)/self.n
        return square(d)-2*np.sqrt(np.maximum(budget,0)*np.maximum(var,0))
    def operators(self):
        return {'raw':np.eye(len(self.V)),'ramp':self.Q,'white':self.U,'difference':self.M}

@lru_cache(maxsize=16)
def solve(n,N,fs,lo=14,hi=32):
    """Return the four band maps and both full-crop maps. No data input."""
    if not N>n:raise ValueError
    F,k=atoms(n,fs,lo,hi)
    l=(N-n)//2
    A=np.zeros((len(F),N));A[:,l:l+n]=F
    ix=np.flatnonzero((np.arange(N//2+1)*fs>=lo*N)&(np.arange(N//2+1)*fs<hi*N))
    if not len(ix)or ix.min()<=0 or 2*ix.max()>=N:raise ValueError
    spectrum=np.fft.rfft(A,axis=-1,norm='ortho')
    cross=np.sqrt(2)*spectrum[:,ix]
    U=psd((cross@cross.conj().T).real)
    G=psd(((cross/(4*np.sin(np.pi*ix/N)**2))@cross.conj().T).real)
    keep=np.zeros_like(spectrum);keep[:,ix]=spectrum[:,ix]
    B=np.fft.irfft(keep,n=N,norm='ortho')
    diag=1/(4*np.sin(np.pi*k/n)**2)
    v=F@(np.arange(n)-(n-1)/2.)
    outer=np.outer(v,v)
    V=np.diag(np.tile(diag,2))+(N-n)/(n*N)*outer
    Q=np.eye(len(v))-outer/(v@v)
    M=np.linalg.solve(V,G.T).T
    S=psd(G-M@G)
    # Cross-check the short covariance via a full spectral calculation.
    s=2*np.sin(np.pi*np.arange(1,spectrum.shape[1])/N)
    a=spectrum[:,1:]/s
    if N%2==0:a[:,-1]/=np.sqrt(2)
    np.testing.assert_allclose(V,2*(a@a.conj().T).real,atol=3.e-10,rtol=2.e-10)
    np.testing.assert_allclose(U,B@A.T,atol=2.e-12)
    # Gap samples are in circular order from last observed to first observed.
    w=B[:,np.r_[l+n:N,:l]]
    length=N-n
    white=B[:,l:l+n]
    bridge=white.copy()
    theta=np.arange(1,length+1)/(length+1.)
    bridge[:,-1]+=w@(1-theta);bridge[:,0]+=w@theta
    tri=np.zeros((3,length));tri[0,1:]=-1;tri[1]=2;tri[2,:-1]=-1
    gap=psd(w@solve_banded((1,1),tri,w.T))
    psd(S-gap)
    return Solution(F,A,B,V,G,U,Q,M,S,white,bridge,gap,l)
def medge(A,x):
    return x@A.T
def decompose(x,y,z):
    """x observed and y target in RMS units, z dict of (estimate,
    response to in-band-only input). Scalar loss is exact including cross term."""
    den=square(x)+square(y)
    for k,(v,a) in z.items():
        loss=square(v-y);removed=square(a-y);res=square(v-a)
        mixed=2*np.sum((a-y)*(v-a),axis=-1)
        np.testing.assert_allclose(loss,removed+res+mixed,atol=1e-10,rtol=5e-9)
        items=dict(risk=loss,pure_loss=removed,unwanted=res,interference=mixed)
        normed={name:np.divide(m,den,out=np.full_like(m,np.nan),where=den>0)for name,m in items.items()}
        normed['distortion']=np.divide(removed,square(y),out=np.full_like(removed,np.nan),where=square(y)>0)
        yield k,normed
