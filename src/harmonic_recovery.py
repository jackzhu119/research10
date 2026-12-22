"""S263. Exact partial harmonic immunity of a smooth exterior estimator.

Use band_recovery's A, B=A P. The data are Cx+Hc, with x a smooth
N-sample vector, C the n-crop, and c arbitrary, with no amplitude limit.
The target remains Bx. For N multiple of n, each excluded harmonic
repeated from the crop is killed by P, so even the dirty long vector
has this same target. DC shifts are immaterial to all these maps.

For observation w, the smooth crop must be w-Hc. Its least possible
energy after bridging the exterior is (w-Hc)' K (w-Hc), where
K = Laplacian_ring(n) - a v v', a=(N-n)/(N-n+1), v=e0-e_last.
Minimizing gives c0=J H'K w, J=(H' K H)^-1. The excess energy splits
exactly as (c-c0)'J^-1(c-c0) plus the gap Dirichlet energy of a free
departure from the bridge of w-Hc. The target varies by -T H(c-c0)
plus B_gap applied to that departure. Thus the image is exactly the
ellipsoid below, sharp in every direction even among nonlinear
predictors given w. If H spans all nonconstant excluded modes,
observing w leaves just the information in Fw, modulo constants. This
proves equivalence without assuming invariance of the competing rule.

Complete sine/cosine pairs give (H'v)' diag(s)^-1 (H'v) = h/n for
h columns, s_k=4 sin^2(pi k/n), as does the unpaired Nyquist column
with h=1. By Sherman-Morrison, the cleaned crop is ordinary subtraction
plus one rank-one correction for every such collection, regardless of
size. Fixed linear combinations for geometry only, no outcome fitting.
"""
from functools import lru_cache
from dataclasses import dataclass
import numpy as np
from band_recovery import solve,square,quadratic,psd

@dataclass(frozen=True)
class Protected:
    H:np.ndarray
    K:np.ndarray
    J:np.ndarray
    L:np.ndarray
    matrix:np.ndarray
    shape:np.ndarray
    ols:np.ndarray
    def energy(self,w):
        t=w@self.L.T
        return square(np.diff(t,axis=-1))+(-self.K[0,-1])*(t[...,0]-t[...,-1])**2
    def radius2(self,w,R2):
        left=R2-self.energy(w)
        if np.any(left < -1.e-9*np.maximum(1.,R2)):raise ValueError('empty conditional set')
        return np.maximum(left,0)*np.linalg.eigvalsh(self.shape)[-1]/self.L.shape[1]

def modes(n,bins):
    bins=tuple(bins)
    if any(int(k)!=k or not 0<k<=n//2 for k in bins)or len(set(bins))!=len(bins):
        raise ValueError('nonconstant real harmonics only')
    H=[];s=[]
    for k in bins:
        theta=2*np.pi*k*np.arange(n)/n
        if 2*k==n:
            H.append((-1.)**np.arange(n)/np.sqrt(n));s.append(4.)
        else:
            H.extend([f(theta)*np.sqrt(2./n)for f in [np.cos,np.sin]])
            s.extend([4*np.sin(np.pi*k/n)**2]*2)
    return np.array(H).reshape(-1,n).T,np.array(s)

def protect(g,bins):
    n,N=g.n,g.N
    if N%n:raise ValueError('noncommensurate context')
    H,s=modes(n,bins)
    if np.any(np.abs(g.F@H)>1.e-10):raise ValueError('in-band mode')
    I=np.eye(n);v=I[0]-I[-1];a=(N-n)/(N-n+1.)
    K=2*I-np.roll(I,1,0)-np.roll(I,-1,0)-a*np.outer(v,v)
    b=H.T@v;q=b/s
    coef=a/(1.-a*len(s)/n)
    np.testing.assert_allclose(b@q,len(s)/n,atol=5.e-13)
    J=np.diag(1/s)+coef*np.outer(q,q)
    P=I-H@H.T
    L=P+coef*np.outer(H@q,v@P)
    np.testing.assert_allclose(L,I-H@J@H.T@K,atol=1.e-9)
    T=g.bridge;Z=T@H
    return Protected(H,K,J,L,T@L,psd(g.gap_shape+Z@J@Z.T),T@P)

@lru_cache(maxsize=8)
def suite(fs):
    if fs%2 or fs<=120:raise ValueError
    n=fs//2;g=solve(n,5*n,fs)
    off=tuple(k for k in range(1,n//2+1) if not 7<=k<16)
    p={k:protect(g,h)for k,h in [('bridge',()),('line60',(30,)),('line50',(25,)),
                                  ('both',(25,30)),('difference',off)]}
    a=p['difference']
    np.testing.assert_allclose(a.matrix,g.M@g.F,atol=1.e-10)
    np.testing.assert_allclose(a.shape,g.S,atol=1.e-10)
    np.testing.assert_allclose(a.L.T@a.K@a.L,g.F.T@np.linalg.solve(g.V,g.F),atol=1.e-10)
    H=p['both'].H
    center=np.eye(n)-1/n
    constant=g.white.copy()
    constant[:,0]+=g.B[:,:g.l].sum(1);constant[:,-1]+=g.B[:,g.l+n:].sum(1)
    m={key:q.matrix for key,q in p.items()}
    m.update(raw=g.F,ramp=g.Q@g.F,constant=constant,ols60=p['line60'].ols,
             centered=g.white@center,centered_both=g.white@(center-H@H.T))
    return g,p,m

def injection(fs,freq):
    """Maximum response for unit-amplitude real sinusoid over all phases."""
    g,pp,M=suite(fs)
    n,N=g.n,g.N
    u=2*np.pi*freq*(np.arange(N)-g.l)/fs
    X=np.column_stack([np.cos(u),np.sin(u)])
    c=X[g.l:g.l+n];y=g.B@X
    def op(a):return np.linalg.norm(a,ord=2)/np.sqrt(n)
    for k,A in M.items():
        yield dict(fs=fs,hz=freq,method=k,output=op(A@c),target=op(y),
              error=op(A@c-y),bridge_change=op((A-M['bridge'])@c))
