"""Prospective calibration with frozen flash order. CP-SAT optional for generation.

Equitable occurrence counts in both symbol and slot depend on the input.
Every solution is accompanied by an integer witness verifiable using NumPy.
Use this only for new prompt assignments. Keep actual EEG labels intact.
"""
import numpy as np
from uniform_panels import _matrix,check,slots,draw


def certify(panels,table,k):
    """Verify every column and return the conditional assignment counts."""
    p=_matrix(panels,k)
    n,m=p.shape
    d,c=check(p,table,k)
    v=slots(p,table)
    if np.any((v<n//m)|(v>(n+m-1)//m)):raise ValueError('temporal imbalance')
    return d,c,v


def _solve(p,k,available,batch,seed,budget):
    """Choose whole columns on remaining incidences. Budget in deterministic seconds."""
    from ortools.sat.python import cp_model as cp
    n,m=p.shape
    rows,cols=np.nonzero(available)
    letters=p[rows,cols]
    q=len(rows)//n
    prog=cp.CpModel()
    x=[[prog.new_bool_var('')for i in range(len(rows))]for _ in range(batch)]
    for y in x:
        for r in range(n):
            prog.add_exactly_one(y[r*q:r*q+q])
        for ix,count in [(cols,m),(letters,k)]:
            for j in range(count):
                b=[y[i]for i in np.flatnonzero(ix==j)]
                if b:prog.add_linear_constraint(sum(b),len(b)//q,(len(b)+q-1)//q)
    # Any complete witness can permute the remaining columns to this order.
    for i,y in enumerate(x):prog.add(y[i]==1)
    if batch>1:
        func=prog.add_exactly_one if batch==q else prog.add_at_most_one
        for same in zip(*x):func(same)
    solver=cp.CpSolver()
    solver.parameters.num_search_workers=1
    solver.parameters.random_seed=int(seed)
    solver.parameters.max_deterministic_time=float(budget)
    solver.parameters.cp_model_presolve=False
    solver.parameters.symmetry_level=0
    solver.parameters.linearization_level=0
    status=solver.solve(prog)
    if status not in [cp.OPTIMAL,cp.FEASIBLE]:return solver.status_name(status),None
    u=np.vstack([[solver.value(b)for b in y]for y in x])
    return 'witness',np.stack([cols[h.astype(bool)]for h in u],axis=1)


def solve(panels,k,seed=520,*,tail=5,budget=3):
    """First try residual equitable loads. Joint fallback covers all assignments.

    If d = aq+b is the load with q colors left, 0<=b<q, removing
    floor(d/q) or ceil(d/q) leaves a(q-1) + b' with 0<=b'<=q-1.
    Thus a complete peeling witness satisfies both original load bounds.
    A failed prefix never certifies global infeasibility.
    """
    p=_matrix(panels,k)
    n,m=p.shape
    if tail<1 or budget<=0:raise ValueError('invalid solver options')
    rng=np.random.default_rng(seed)
    if m>tail:
        # Different orderings of the constraints give different residual graphs.
        # Only search order changes. Every proposed assignment is put back on
        # the identical original schedule and original alphabet.
        for trial in range(16):
            ranks=rng.permutation(n)
            z=p[ranks]
            ok=np.ones_like(z,bool)
            parts=[]
            q=m
            while q>0:
                r=q if q<=tail else 1
                _,j=_solve(z,k,ok,r,seed+trial,min(.4,budget))
                if j is None:break
                ok[np.arange(n)[:,None],j]=False
                parts.append(j);q-=r
            if q==0:
                a=np.take_along_axis(z,np.hstack(parts),axis=1)[np.argsort(ranks)]
                certify(p,a,k)
                return 'residual',a
    st,j=_solve(p,k,np.ones_like(p,bool),m,seed,budget)
    if j is None:return st,None
    a=np.take_along_axis(p,j,axis=1)
    certify(p,a,k)
    return 'joint',a


def candidate(rng):
    """A 55-by-14 panel and 11 possible five-row absence patterns fixed first."""
    x=np.vstack([rng.permutation(28).reshape(2,14)for _ in range(27)]+
                [rng.permutation(28)[:14][None]])
    g=rng.permutation(55)%11
    return x[rng.permutation(55)],np.arange(11)[:,None]!=g


def verify_book(p,masks,book,k):
    """Check all possible absence patterns and every prospective prompt."""
    p=_matrix(p,k)
    masks=np.asarray(masks)
    book=np.asarray(book)
    r=len(masks);n,m=p.shape
    if not r or masks.shape!=(r,n) or masks.dtype!=bool or not np.all(masks.sum(0)==r-1):
        raise ValueError('each row must be absent from exactly one pattern')
    if not np.all(masks.sum(1)==n-n//r)or k==m:
        raise ValueError('invalid absent-row design')
    if book.shape!=(r,n,m) or np.any(book[~masks]!=-1):raise ValueError('wrong book')
    for a,on in zip(book,masks):
        certify(p[on],a[on],k)
    return True


def issue(p,masks,book,k,rng):
    """Use fresh independent randomness after schedule design. Keep answers hidden."""
    p=_matrix(p,k)
    verify_book(p,masks,book,k)
    j=rng.integers(len(masks))
    return draw(p,masks[j],book[j],k,rng)
