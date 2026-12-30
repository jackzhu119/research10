"""S710. Directional bounds for a once-rounded symmetric tangent or CSP head.

Model, limitations and floor check as in rounding_margin. This is a bound
in exact real arithmetic for round-to-nearest parameter uncertainty alone.
No outward rounding of the numerical eigensolver or of the input is assumed.

For a stored factor H, unknown additive error D with |D|<=R entrywise,
and normalized scatter V, the perturbed Gram A=HVH' changes by
      T = T1 + T2 = DVH' + HVD' + DVD'.
In the tangent model V includes diagonal loading. The scalar log score uses
a symmetric matrix W satisfying <W,log A> = w' svec(log A). Its first
differential in H is <2 L_A(W) H V, D>, where L_A is the self-adjoint
Frechet derivative of log, implemented with divided differences. Because
H has only one stored copy of each off-diagonal, combine its two derivatives
BEFORE taking absolute values. The worst linear response over a rectangular
cell is the sum of absolute derivatives times their individual half-spacings.

Let U=A^(-1/2) D V^(1/2), so ||U||_2^2 <= ||U||_F^2 <=
    tr(|A^-1| R |V| R') = d2
with absolute values entrywise. A^(-1/2) H V^(1/2) is row orthogonal.
Then ||A^(-1/2) T A^(-1/2)||_2 <= rho=2 sqrt(d2)+d2.
If rho<1, use the resolvent integral for the matrix logarithm.
For G=(A+tI)^(-1/2), S=GTG, K=G A^(1/2), the nonlinear remainder
  log(A+T) - log A - L_A(T) = -integral G S^2 (I+S)^-1 G dt
is negative semidefinite. Writing S=K E K with ||E||<=rho and K^2<=I,
  S^2 (I+S)^-1 <= S^2/(1-rho) <= rho^2 K^2/(1-rho)
in Loewner order. Integral G K^2 G dt = I. As 0<=T2<=d2 A and L_A is
positive, L_A(T2) lies in [0,d2 I]. Thus the full error left after
linearizing about H lies between -rho^2/(1-rho) I and d2 I. Split W
into its positive and negative parts to bound the signed trace.

For CSP use the same argument per scalar log power, including total
power (coefficient -sum(w)). Direct entrywise bounds on T1 and T2
give |T/P|<=rho. The scalar remainder from log(1+t)-t is between
-rho^2/[2(1-rho)] and zero by integrating -t/(1+t).
Both heads add the linear error in weights and intercept plus a bound
on the weight-times-feature interaction. Intersect with the original
S705 absolute envelope. Nonfinite results give no new certificate.
Neither the reference coefficients nor measured residuals are required.
"""
import numpy as np
from portable_masks import as_names,unpack
from power_state import validate,powers,features
from personal_quiet import tangent,load_cov
from rest_mdm import normalize
from rounding_margin import radius,change,certify


def log_divided(lam):
    """Stable symmetric divided-difference matrix, including multiplicities."""
    x=lam[:,:,None];y=lam[:,None,:]
    u=np.minimum(x,y)
    d=np.abs(x-y)
    return np.divide(np.log1p(d/u),d,out=1./u,where=d>0)


def moments(h,v,w):
    a=h@v@h.T
    a=.5*(a+a.swapaxes(1,2))
    eig,Q=np.linalg.eigh(a)
    if (eig<=0).any():raise ArithmeticError('Nonpositive stored Gram')
    qi=Q.swapaxes(1,2)
    inv=(Q/eig[:,None,:])@qi
    d=len(h)
    i,j=np.triu_indices(d)
    W=np.zeros((d,d));W[i,j]=w/np.where(i==j,1.,np.sqrt(2.));W[j,i]=W[i,j]
    L=Q@(log_divided(eig)*(qi@W@Q))@qi
    grad=2*L@h@v
    packed=grad[:,i,j]+np.where(i!=j,grad[:,j,i],0.)
    return packed,inv,np.linalg.eigvalsh(W),eig


def matrix_bound(h,v,w,r,rw,scale):
    grad,inv,direction,eig=moments(h,v,w)
    linear=np.abs(grad)@r[np.triu_indices(len(h))]
    d2=np.sum(np.abs(inv)*(r@np.abs(v)@r.T),axis=(1,2))
    rho=2*np.sqrt(d2)+d2
    c=rho**2/np.where(rho<1,1-rho,np.nan)
    positive=np.maximum(direction,0).sum()
    negative=np.maximum(-direction,0).sum()
    remainder=np.maximum(c*positive+d2*negative,c*negative+d2*positive)
    error=np.linalg.norm(r)*scale
    low=np.sqrt(eig[:,0]);top=np.sqrt(eig[:,-1])+error
    # S705 proof and strict floor-inactive domain along the whole segment.
    interaction=np.linalg.norm(rw)*change(error,low)
    floor=np.maximum(1.e-12,1.e-7*top**2)
    return np.where(low>error+np.sqrt(floor),linear+remainder+interaction,np.inf)


def csp_grad(h,v,w):
    p=powers(v,h);total=p.sum(1,keepdims=True)
    grad=2*(w[None,:]/p-w.sum()/total)[:,:,None]*(h@v)
    return grad,p


def scalar_bound(h,v,w,r,rw):
    grad,p=csp_grad(h,v,w)
    linear=(np.abs(grad)*r).sum((1,2))
    def extend(arr):return np.column_stack((arr,arr.sum(1)))
    p5=extend(p)
    u=extend(2*np.sum(np.abs(h@v)*r,axis=2))/p5
    d2=extend(powers(np.abs(v),r))/p5
    rho=u+d2
    den=np.where(rho<1,1-rho,np.nan)
    c=rho**2/(2*den)
    weights=np.r_[w,-w.sum()]
    pos=np.maximum(weights,0);neg=np.maximum(-weights,0)
    remainder=np.maximum(c@pos+d2@neg,c@neg+d2@pos)
    err=-np.log1p(-np.where(rho<1,rho,np.nan))
    interaction=(err[:,:4]+err[:,4:])@rw
    return linear+remainder+interaction


def directional(kind,packed,x,sites):
    """Same point score as S705. Take the better of two valid analytic bounds."""
    score,old,_=certify(kind,packed,x,sites)
    d=len(as_names(sites))-1
    h,w,_=unpack(kind,d,packed);r,rw,rb=unpack(kind,d,radius(packed))
    v=normalize(validate(x,d))
    if kind=='tangent':v=load_cov(v)
    sym=.5*(v+v.swapaxes(-1,-2));eig=np.linalg.eigvalsh(sym)
    with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
        if kind=='tangent':
            feat=tangent(v,h)
            try:extra=matrix_bound(h,sym,w,r,rw,np.sqrt(eig[:,-1]))
            except (np.linalg.LinAlgError,ArithmeticError):
                extra=np.full(len(x),np.inf)
        else:
            feat=features(powers(v,h))
            extra=scalar_bound(h,sym,w,r,rw)
        trial=rb+np.abs(feat)@rw+extra
    ok=(eig[:,0]>=0)&np.isfinite(trial)&(trial>=0)
    bound=np.minimum(old,np.where(ok,trial,np.inf))
    return score,bound,np.abs(score)>bound


def checked_score(bank,x,sites):
    s=as_names(sites)
    return directional(bank.kind,bank.coefficients(s),x,s)
