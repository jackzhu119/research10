"""Learn a mixture of dense filters using stop-geometry summaries only."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from inverse_projection import Objective,solve,pairs,project,score,orient,agree

def block_cost(data,w):
    i,j,a=pairs(data)
    r=abs(project(data,w)).max(axis=1)
    b=np.unique(data.block)
    ids=np.searchsorted(b,data.block[i])
    assert np.array_equal(np.unique(ids),np.arange(len(b)))
    den=r[i]+r[j]
    x=np.divide(r[i]-r[j],den,out=np.zeros_like(den),where=den>0)
    return np.bincount(ids,weights=x*x*a)*len(b)

def costs(data,model):
    return np.stack([block_cost(data,w) for w in model],axis=1)

def refit(job):
    d,seed,prior=job
    best,_=solve(d,seed)
    w=best['w']
    if prior is not None:
        obj=Objective(d)
        start=(prior@np.linalg.inv(obj.forward.T)).ravel()
        fit=minimize(obj,start,jac=True,method='L-BFGS-B',
                     options=dict(maxiter=200,maxls=50,ftol=1e-13,gtol=1e-9))
        candidates=[prior,w,obj.original(fit.x)]
        w=min(candidates,key=lambda t:score(d,t))
    return w

def greedy(matrix,k):
    chosen=[]
    residual=np.full(len(matrix),np.inf)
    for _ in range(k):
        z=np.minimum(residual[:,None],matrix).mean(0)
        z[chosen]=np.inf
        best=z.argmin()
        chosen.append(best)
        residual=np.minimum(matrix[:,best],residual)
    return np.array(chosen)

def group_index(data):
    b,ix=np.unique(data.block,return_inverse=True)
    return b,ix

def learn(data,pool,seed,k=5):
    b,ix=group_index(data)
    if len(b)<k:raise ValueError('Fewer calibration blocks than candidate laws')
    # A separate block fit is an initial center, never a labelled assignment.
    init=list(pool.imap(refit,((data.subset(ix==j),seed+j,None) for j in range(len(b)))))
    matrix=costs(data,init)
    loc=greedy(matrix,k)
    model=[init[j] for j in loc]
    log=[];visited=set();prev=np.inf
    while True:
        matrix=costs(data,model)
        task=matrix.argmin(axis=1)
        objective=matrix.min(axis=1).mean()
        assert objective<=prev+1e-11
        log.append(dict(iteration=len(log),objective=objective,**{f'size{j}':sum(task==j) for j in range(k)}))
        code=tuple(task)
        if code in visited:break
        visited.add(code)
        prev=objective
        nonempty=list(np.unique(task))
        for j,w in zip(nonempty,pool.imap(refit,((data.subset(task[ix]==j),seed+2000+j,model[j])
                        for j in nonempty)),strict=True):
            model[j]=w
    return model,task,log

def name_models(data,requests,model,assignment):
    _,ix=group_index(data)
    oriented=[]
    for j,w in enumerate(model):
        use=(assignment[ix]==j)&data.early
        names,votes=orient(project(data,w),requests,use)
        oriented.append(names)
    return oriented

def forecast(data,model,names,selected):
    """All terminal estimates are complete before any reference label is used."""
    _,ix=group_index(data)
    p=np.zeros((len(ix),4));loss=np.empty(len(selected))
    for j,(w,t) in enumerate(zip(model,names,strict=True)):
        ok=selected[ix]==j
        if not ok.any():continue
        v=project(data.subset(ok),w)
        for code in range(1,5):p[ok,code-1]=agree(v,code,t)
        loss[selected==j]=block_cost(data.subset(ok),w)
    np.testing.assert_allclose(p.sum(axis=1),1.)
    return p,loss
