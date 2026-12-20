"""Unlabelled sparse controller clustering. Fitting only consumes anonymous Designs."""
from dataclasses import dataclass
import multiprocessing as mp
import numpy as np
from joint_search import Joint
from plane import basis
from inverse_projection import score,project,orient,agree,pairs
from stop_mixture import greedy,block_cost,group_index
from wide_moments import MODES

@dataclass
class Center:
    ref: str
    w: np.ndarray

def fit_one(d):
    engine=Joint(d,1)
    a,_=engine.solve_joint()
    return basis(d,a)

def fast_project(d,w):
    """Skip absent coordinates in the full symmetric quadratic forms."""
    z=np.empty((len(d.block),2))
    for k,x in enumerate(w):
        a=np.flatnonzero(x)
        if len(a)==0:raise ValueError('Empty coordinate')
        b=x[a]
        num=b@d.g[:,k,a].T
        var=(b[:,None]*b[None,:]).reshape(-1)@d.cov[:,k,a[:,None],a[None,:]].reshape(len(d.block),-1).T
        if np.any(var<=0):raise ValueError('Zero projected reference variation')
        z[:,k]=num/np.sqrt(var)
    return z

def many_costs(d,candidates):
    i,j,a=pairs(d)
    blocks,ix=group_index(d)
    b=ix[i]
    if len(np.unique(b))!=len(blocks):raise ValueError('Missing calibration pairs')
    loss=np.empty((len(blocks),len(candidates)))
    for h,w in enumerate(candidates):
        rad=abs(fast_project(d,w)).max(axis=1)
        x=rad[i];y=rad[j]
        gap=np.divide(x-y,x+y,out=np.zeros_like(x),where=(x+y)>0)
        loss[:,h]=np.bincount(b,weights=a*gap*gap)*len(blocks)
    return loss

def views(table):
    return {mode:table.design(mode) for mode in MODES}

def by_model(inputs,models):
    if not all(m.ref in inputs for m in models):raise ValueError("Unknown history")
    n=len(np.unique(next(iter(inputs.values())).block))
    q=np.empty((n,len(models)))
    for ref,d in inputs.items():
        indices=[j for j,m in enumerate(models) if m.ref==ref]
        if indices:
            q[:,indices]=many_costs(d,[models[j].w for j in indices])
    return q

# The Linux fork pool inherits unlabelled designs read-only. Send only indices.
def _prepare(inputs):
    global views_by_mode
    views_by_mode=inputs

def _solve(job):
    mode,idx=job
    d=views_by_mode[mode]
    w,meta=fit_one(d.subset(idx))
    return Center(mode,w),meta['best']

def refits(pool,indices):
    keys=list(indices)
    work=[(ref,indices[h]) for h in keys for ref in MODES]
    results=pool.map(_solve,work,chunksize=1)
    size=len(MODES)
    return {key:results[j*size:(j+1)*size] for j,key in enumerate(keys)}

def learn(inputs,threads,k=5):
    if tuple(inputs)!=MODES:raise ValueError('Incomplete reference bank')
    data=inputs[MODES[0]]
    b,ix=group_index(data)
    if len(b)<k:raise ValueError('Too few blocks for mixture')
    for d in inputs.values():
        assert np.array_equal(data.block,d.block) and np.array_equal(data.early,d.early)
    with mp.get_context('fork').Pool(threads,initializer=_prepare,initargs=(inputs,)) as pool:
        init=refits(pool,{h:np.flatnonzero(ix==h) for h in range(len(b))})
        bank=[m for h in init.values() for m,c in h]
        matrix=by_model(inputs,bank)
        ids=greedy(matrix,k)
        model=[bank[i] for i in ids]
        logs=[];seen=set();last=np.inf
        while True:
            cost=by_model(inputs,model)
            task=cost.argmin(axis=1)
            obj=cost.min(axis=1).mean()
            assert obj<=last+1e-10
            logs.append(dict(step=len(logs),cost=obj,**{f'n{j}':sum(task==j) for j in range(k)},
                             **{f'ref{j}':v.ref for j,v in enumerate(model)}))
            if tuple(task) in seen:break
            seen.add(tuple(task));last=obj
            batch=refits(pool,{j:np.flatnonzero(task[ix]==j) for j in np.unique(task)})
            for j,fits in batch.items():
                old=cost[task==j,j].mean()
                model[j]=min([(model[j],old)]+fits,key=lambda t:t[1])[0]
        one=refits(pool,{0:np.arange(len(ix))})[0]
        single=min(one,key=lambda v:v[1])[0]
    return model,task,logs,[single]

def name(inputs,cmd,model,assignment):
    labels=[]
    for j,m in enumerate(model):
        d=inputs[m.ref];_,ix=group_index(d)
        use=(assignment[ix]==j)&d.early
        q=fast_project(d,m.w)
        labels.append(orient(q,cmd,use)[0])
    return labels

def route(table,model):
    z=np.empty((len(np.unique(table.block)),len(model)))
    for ref in dict.fromkeys(v.ref for v in model):
        idx=[i for i,v in enumerate(model) if v.ref==ref]
        z[:,idx]=many_costs(table.design(ref),[model[j].w for j in idx])
    return z

def forecast(table,model,names,assignment):
    _,ix=np.unique(table.block,return_inverse=True)
    p=np.zeros((len(ix),4))
    costs=np.full(len(assignment),np.nan)
    for j,(m,t) in enumerate(zip(model,names,strict=True)):
        ok=assignment[ix]==j
        if not ok.any():continue
        d=table.subset(ok).design(m.ref)
        z=fast_project(d,m.w)
        np.testing.assert_allclose(z,project(d,m.w),atol=1e-9)
        for code in range(1,5):
            p[ok,code-1]=agree(z,code,t)
        costs[assignment==j]=block_cost(d,m.w)
    assert np.isfinite(costs).all()
    np.testing.assert_allclose(p.sum(1),1)
    return p,costs
