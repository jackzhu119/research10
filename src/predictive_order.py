"""S78. Select mixture order by prospective unlabelled stop dispersion.

Training only needs run two, with past command-specific moments. The validation
matrix has the identical ordering of the same blocks on the subsequent run.
No clustering is repeated on the validation run.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib,json,math,multiprocessing as mp
import numpy as np
from blind_sparse import Center,by_model,refits,_prepare
from stop_mixture import greedy,group_index
from wide_moments import MODES
from ternary import native

@dataclass
class Solution:
    k:int
    model:list
    assignment:np.ndarray
    cost:np.ndarray
    steps:list
    tied:int

def signature(m):
    return (m.ref,tuple(map(tuple,m.w.astype(int))))

def encode(fits):
    return [[m.ref,m.w.astype(int).tolist(),float(c)] for m,c in fits]
def decode(record):
    return [(Center(ref,np.array(w,dtype=int)),float(c)) for ref,w,c in record]

def fingerprint(inputs):
    h=hashlib.sha256()
    for f in ['predictive_order.py','blind_sparse.py','ternary.py','ternary.cpp','joint_search.py','plane.py','inverse_projection.py']:
        h.update(Path(__file__).with_name(f).read_bytes())
    start=inputs[MODES[0]]
    for arr in (start.block,start.early):
        h.update(np.ascontiguousarray(arr))
    for tag,d in inputs.items():
        h.update(tag.encode())
        for x in [d.g,d.cov]:h.update(np.ascontiguousarray(x))
    return h.hexdigest()

class Cache:
    def __init__(self,pool,ix,folder):
        self.pool=pool;self.ix=ix;self.values={};self.folder=folder
        if folder is not None:folder.mkdir(parents=True,exist_ok=True)
    def path(self,key):
        return self.folder/(hashlib.sha256(np.asarray(key,'<i8').tobytes()).hexdigest()+'.json')
    def compute(self,groups):
        ask={}
        for key in groups:
            if key in self.values:continue
            if self.folder is not None and self.path(key).is_file():
                obj=json.loads(self.path(key).read_text())
                assert tuple(obj['blocks'])==key
                self.values[key]=decode(obj['items'])
                continue
            ask[key]=np.flatnonzero(np.isin(self.ix,key))
        if ask:
            ans=refits(self.pool,ask)
            for key,fits in ans.items():
                assert len(fits)==len(MODES)
                self.values[key]=fits
                if self.folder is not None:
                    path=self.path(key);tmp=path.with_suffix('.part')
                    tmp.write_text(json.dumps(dict(blocks=key,items=encode(fits)),allow_nan=False))
                    tmp.replace(path)
        return [self.values[key] for key in groups]

def reduce_empty(model,mat):
    used=np.unique(mat.argmin(1))
    return [model[j] for j in used],mat[:,used]

def refine(inputs,cache,initial):
    seen=set();log=[];last=np.inf;model=initial
    while True:
        mat=by_model(inputs,model)
        model,mat=reduce_empty(model,mat)
        task=mat.argmin(1);cost=mat.min(1)
        tied=int(sum((mat==cost[:,None]).sum(1)>1))
        objective=cost.mean()
        assert objective<=last+1.e-10
        log.append(float(objective))
        code=tuple(task)
        if code in seen:break
        seen.add(code);last=objective
        keys=[tuple(int(i) for i in np.flatnonzero(task==j)) for j in range(len(model))]
        candidates=cache.compute(keys)
        model=[min([(m,cost[task==j].mean()),*opts],key=lambda t:t[1])[0]
              for j,(m,opts) in enumerate(zip(model,candidates,strict=True))]
    return Solution(len(initial),model,task,cost,log,tied)

def fit_path(inputs,threads,checkpoint=None):
    if tuple(inputs)!=MODES:raise ValueError('Requires all S52 references in original order')
    data=inputs[MODES[0]]
    b,ix=group_index(data)
    for d in inputs.values():
        assert np.array_equal(data.block,d.block) and np.array_equal(data.early,d.early)
    folder=checkpoint/fingerprint(inputs) if checkpoint is not None else None
    limit=math.ceil(math.sqrt(len(b)))
    native()
    with mp.get_context('fork').Pool(threads,initializer=_prepare,initargs=(inputs,)) as pool:
        cache=Cache(pool,ix,folder)
        bank=[m for rows in cache.compute([(j,) for j in range(len(b))]) for m,c in rows]
        print('fitted initial library',len(bank),flush=True)
        matrix=by_model(inputs,bank)
        ids=greedy(matrix,limit)
        path=[]
        for k in range(1,limit+1):
            sol=refine(inputs,cache,[bank[j] for j in ids[:k]])
            path.append(sol)
            print('order',k,'active',len(sol.model),'loss',round(sol.cost.mean(),6),
                  'steps',len(sol.steps),'cached',len(cache.values),flush=True)
    return path

def unique_centers(path):
    ordered={signature(m):m for fit in path for m in fit.model}
    return list(ordered.values())

def validation(path,matrix,library):
    loc={signature(m):i for i,m in enumerate(library)}
    scores=[]
    for s in path:
        if len(s.assignment)!=len(matrix):raise ValueError('Mismatched blocks')
        position=np.array([loc[signature(m)] for m in s.model])
        scores.append(matrix[np.arange(len(matrix)),position[s.assignment]])
    a=np.stack(scores,axis=1)
    if not np.isfinite(a).all():raise ValueError('Non-finite predictive losses')
    return a

def select(cost):
    if cost.ndim!=2 or not np.isfinite(cost).all():raise ValueError('Need block by order cost matrix')
    return int(np.argmin(cost.mean(0)))

def frequency(cost,people,seed=780001,draws=20000):
    # Within-person blocks travel together. Sum of losses suffices for ordering.
    labels,ix=np.unique(people,return_inverse=True)
    x=np.zeros((len(labels),cost.shape[1]))
    np.add.at(x,ix,cost)
    rng=np.random.default_rng(seed)
    mass=rng.multinomial(len(x),np.full(len(x),1./len(x)),size=draws)
    idx=(mass@x).argmin(1)
    return np.bincount(idx,minlength=cost.shape[1])/draws
