"""S95. Variable projection of affine nuisance gains through a Burg amplitude gradient."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from burg_attribution import amplitude

def detrend(wave,linear):
    """Last dimension is time. Project off 1 and optionally time."""
    x=np.asarray(wave,dtype=float)
    y=x-x.mean(axis=-1,keepdims=True)
    if linear:
        t=np.arange(x.shape[-1],dtype=float)
        t-=t.mean()
        y-=((y@t)/(t@t))[...,None]*t
    return y

def center(x,owner,count):
    return x-(np.bincount(owner,weights=x)/count)[owner]

@dataclass
class Calibration:
    matrix:np.ndarray
    scale:np.ndarray
    control:np.ndarray
    sign:np.ndarray
    owner:np.ndarray
    count:np.ndarray
    target:np.ndarray
    center_site:int
    def __post_init__(self):
        n=len(self.owner)
        if self.matrix.shape!=(len(self.scale),n*160):raise ValueError('Wrong calibration matrix')
        if self.count.sum()!=n or self.count.min()<3:raise ValueError('Invalid trial sizes')
        self.free=np.arange(len(self.scale))!=self.center_site
        if not self.free.any():raise ValueError('Need candidate electrodes')

    def unpack(self,u):
        v=np.empty(len(self.scale));v[self.free]=u
        v[self.center_site]=self.scale[self.center_site]
        return v

    def pack(self,w):return (np.asarray(w)*self.scale)[self.free]

    def objective(self,u):
        # Detrending acts within the data matrix. The candidate sensor has arbitrary scale.
        v=self.unpack(u)
        raw=(v@self.matrix).reshape(-1,160)
        value,grad=amplitude(raw)
        z=self.control+self.sign*value
        y=center(z,self.owner,self.count)
        norm=np.sqrt(np.bincount(self.owner,weights=y*y))
        if (norm==0).any():raise ValueError('Constant projected control')
        normed=y/norm[self.owner]
        rho=np.bincount(self.owner,weights=normed*self.target)
        dz=(normed*rho[self.owner]-self.target)/(norm[self.owner]*len(rho))
        g=self.matrix@(grad*(self.sign*dz)[:,None]).ravel()
        return float(1.-rho.mean()),g[self.free]

    def fit(self,initial):
        u=self.pack(initial)
        start=self.objective(u)[0]
        sol=minimize(self.objective,u,method='L-BFGS-B',jac=True,
            options={'maxiter':160,'ftol':1.e-13,'gtol':1.e-8,'maxls':30})
        q=self.unpack(sol.x)/self.scale
        extra=dict(calibration_trials=len(self.count),calibration_updates=len(self.owner),start=start,
           objective=sol.fun,iterations=sol.nit,gradient=np.max(abs(sol.jac)),converged=sol.success,status=sol.status)
        return q,extra

def build(segments,anchor,unknown,site,reverse=False):
    """Each segment is (C by N by 160 subwindows, signed observed velocity, LR or UD)."""
    signs=np.array([[-1.,1.],[-1.,-1.]])
    windows=[];target=[];co=[];responses=[];lengths=[]
    for x,y,axis in segments:
        if axis not in ('LR','UD') or x.shape[1:]!=(len(y),160):raise ValueError('Trial shape mismatch')
        take=np.isfinite(y)
        v=y[take].astype(float)
        if len(v)<3 or np.ptp(v)==0:continue
        if reverse:v=v[::-1]
        v-=v.mean()
        target.append(v/np.linalg.norm(v))
        windows.append(detrend(x[:,take,:],axis=='LR'))
        mu=signs[int(axis=='UD')]
        co.append(np.full(len(v),mu[1-unknown]))
        responses.append(np.full(len(v),mu[unknown]))
        lengths.append(len(v))
    count=np.array(lengths)
    if not len(count):raise ValueError('No valid velocity trials')
    owner=np.repeat(np.arange(len(count)),count)
    mat=np.ascontiguousarray(np.concatenate(windows,axis=1).reshape(len(anchor),-1))
    scale=np.sqrt(np.einsum('ij,ij->i',mat,mat)/mat.shape[1])
    if not (scale>0).all():raise ValueError('Empty channel in the supplied sensor set')
    fixed=np.concatenate(co)*amplitude((anchor@mat).reshape(-1,160),False)
    mat/=scale[:,None]
    return Calibration(mat,scale,fixed,np.concatenate(responses),owner,count,np.concatenate(target),site)

def quarter(w):
    return np.rint(4.*np.asarray(w))/4.
