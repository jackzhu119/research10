"""Nuisance projection with an exact finite-group expectation for shuffled covariates."""
import numpy as np

def center(x,groups):
    z=np.asarray(x,dtype=float).copy()
    for label in np.unique(groups):
        sl=groups==label
        z[sl]-=z[sl].mean(0)
    return z

def basis(z):
    n,d=z.shape
    if not d:return np.empty((n,0))
    s=np.linalg.norm(z,axis=0)
    z=z[:,s>0]/s[s>0]
    if z.shape[1]==0:return np.empty((n,0))
    u,w,_=np.linalg.svd(z,full_matrices=False)
    return u[:,w>w[0]*max(z.shape)*np.finfo(float).eps]

def evaluate(features,response,z,groups,weight):
    if len(features)!=len(response) or len(z)!=len(response):raise ValueError('Misaligned observations')
    if weight.min()<=0:raise ValueError('Weights must be positive')
    root=np.sqrt(weight)
    x=center(features,groups)*root[:,None]
    y=center(response,groups)*root
    q=basis(center(z,groups)*root[:,None])
    entire=y@x
    aligned=entire-(y@q)@(q.T@x)
    diag=(q*q).sum(1)
    cost=np.zeros_like(entire)
    for g in np.unique(groups):
        f=groups==g
        assert np.ptp(weight[f])==0
        if f.sum()==1:continue
        loss=diag[f].sum()/(f.sum()-1)
        assert -.00000001<=loss<=1.00000001
        cost+=(y[f]@x[f])*loss
    dof=len(y)-len(set(groups))-q.shape[1]
    sham=entire-cost
    return dict(raw=entire,residual=aligned,sham=sham,extra=sham-aligned),dict(rows=len(y),
        cells=len(set(groups)),rank=q.shape[1],dof=dof,weight_max=diag.max())
