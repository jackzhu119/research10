"""S192. Two orders of the chain rule for prequential command scoring.

A design pi assigns positive mass to a finite collection of complete paths.
It may contain structured correlations. Prior to observation X_t, weight
each path by pi times all earlier factors. Multiply these current weights by
a nonnegative value l_t(h,j) where h is that path's past, j its current
command. The factor can depend on all observed covariates through t, but
must be identical on paths with the same prefix. Write Z for its weighted
mean and h*, j* for truth. Let Z_j be its mean on j=j*, Z_h on h=h*.
Let rho and d denote forecast distributions just before and after the
update and b any fixed positive baseline. For positive support define

  O = log(rho(j*)/b(j*)),                 C = log(Z_j/Z)
  U = log(l_t(h*,j*)/Z_h),                A = log(Z_h/Z)
  M = log(l_t(h*,j*)/Z_j),                B = log(l_t(h*,j*)/Z).

Then log(d(j*)/b(j*)) = O + C and B = C+M = U+A. Here C is the change
of log probability for this slot, M the change for past commands given
that slot, U the change for this slot given the true history, and A the
change for the history. B is the observation's joint change for the prefix.
This is pointwise algebra, not a calibration assertion. Summing B through
any t telescopes to log posterior / prior probability of the true prefix,
since all earlier factors are constant on that prefix. Hence
  sum B <= -log pi(true prefix).
Also each U <= -log pi(j*|h*) and summing U obeys the same bound.
A deterministic next choice forces U=0. If l_t depends on the path only
through j then M=0 and the bound applies to sum C. For indicator-valued
compatibility filters on a retained true path M>=0, so also sum C is
bounded. This last result need not apply to arbitrary positive emissions:
M may be negative. O+C can count the same evidence repeatedly.

If pi and observation kernels are correct and exogenous commands have no
dependence on earlier observations given earlier commands, the expected
C,M,U,A,B are conditional mutual informations. At a fixed t expectations
equal the chain rule I(Y_<=t; X_t | X_<t) in two orders. For b equal to the
nominal marginal, E O is I(Y_t; X_<t). These interpretations can fail under
a wrong law, interventions, or fitting to held outcomes. All logs are nats.
"""
from itertools import product,permutations
import numpy as np
KEYS=['total','old','current','history_given_current','choice','history','path','surprisal']

def check(bank,w,L):
    if bank.ndim!=2 or not np.issubdtype(bank.dtype,np.integer):raise ValueError('Bad paths')
    if len(np.unique(bank,axis=0))!=len(bank):raise ValueError('Collapse duplicates')
    if w.shape!=(len(bank),) or min(w)<=0 or not np.isclose(w.sum(),1):raise ValueError('Invalid mass')
    if L.shape!=bank.shape or not np.isfinite(L).all() or (L<0).any():raise ValueError('Bad factors')
    for t in range(bank.shape[1]):
        _,inv=np.unique(bank[:,:t+1],axis=0,return_inverse=True)
        for j in range(max(inv)+1):
            if np.ptp(L[inv==j,t])>1.e-13:raise ValueError('Factor uses future command')

def account(bank,w,L,i,validate=True):
    if validate:check(bank,w,L)
    if np.any(L[i]<=0):raise ValueError('Zero support on observation')
    r=w.copy();rows=[];log=np.log
    past=np.ones(len(w),bool)
    for t,a in enumerate(L.T):
        match=bank[:,t]==bank[i,t];joint=match&past
        b=w[match].sum();rho=r[match].sum()
        z=a@r;zj=a[match]@r[match]/rho;zh=a[past]@r[past]/r[past].sum()
        r*=a/z;d=r[match].sum()
        rows.append([log(d/b),log(rho/b),log(zj/z),log(a[i]/zj),log(a[i]/zh),log(zh/z),
              log(a[i]/z),-log(w[joint].sum()/w[past].sum())])
        if abs(sum(x[6] for x in rows)-log(r[joint].sum()/w[joint].sum()))>1.e-9:
            raise ArithmeticError('Prefix telescoping error')
        past=joint
    out=np.asarray(rows).T
    total,old,c,m,u,h,p,s=out
    if (any(np.max(abs(z))>1.e-10 for z in [total-old-c,p-c-m,p-u-h]) or
        np.max((p-s).cumsum())>1.e-10 or np.max(u-s)>1.e-10):raise ArithmeticError('Chain rule')
    return out

def family(case):
    if case=='permutation':
        bank=np.array(list(permutations(range(3))))
        gen=.8*np.eye(3)[bank]+.2/3
    elif case in ('one_index','wrong'):
        bank=np.array([[0,1,0,0,1,0],[1,0,1,1,0,1]])
        gen=.8*np.eye(2)[bank]+.1
    elif case in ('pending','exact'):
        a=np.array(list(product(range(2),repeat=3)))
        bank=np.stack([a,1-a],axis=2).reshape(len(a),-1)
        gen=np.full((*bank.shape,2),.5)
        gen[:,1::2]=np.eye(2)[bank[:,::2]]
        if case=='pending':gen=.8*gen+.1
    elif case=='history':
        bank=np.array(list(product(range(2),repeat=2)))
        gen=np.full((*bank.shape,2),.5)
        gen[:,1,1]=[.1,.4,.1,.99];gen[:,1,0]=1-gen[:,1,1]
    else:raise ValueError
    return bank,np.ones(len(bank))/len(bank),gen,gen[:,:,::-1] if case=='wrong' else gen

def enumerate_case(case):
    bank,w,gen,model=family(case)
    T=bank.shape[1]
    for j in range(gen.shape[-1]):check(bank,w,model[:,:,j])
    expected=np.zeros((len(KEYS),T));mass=0.;paths=0;small_m=0;max_total=0
    for x in product(range(gen.shape[-1]),repeat=T):
        likelihood=model[:,np.arange(T),list(x)]
        prob=w*gen[:,np.arange(T),list(x)].prod(1)
        for i in np.flatnonzero(prob):
            m=account(bank,w,likelihood,i,False)
            expected+=prob[i]*m;mass+=prob[i];paths+=1
            small_m=min(small_m,m[3].min());max_total=max(max_total,(m[0]-m[-1]).sum())
    if abs(mass-1)>1.e-10:raise ArithmeticError('Mass')
    if case!='wrong' and expected.min()<-1.e-10:raise ArithmeticError('Expectation')
    return dict(paths=paths,most_negative_refinement=small_m,max_total_excess=max_total),expected

if __name__=='__main__':
    from pathlib import Path
    import sys,pandas as pd
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
    records=[];steps=[]
    for k in ['permutation','one_index','pending','exact','history','wrong']:
        r,a=enumerate_case(k)
        records.append(dict(case=k,**r,**dict(zip(KEYS,a.sum(1)))))
        steps.extend([dict(case=k,t=i+1,**dict(zip(KEYS,s))) for i,s in enumerate(a.T)])
    t=pd.DataFrame(records)
    t.to_csv(out/'totals.csv',index=False);pd.DataFrame(steps).to_csv(out/'steps.csv',index=False)
    print(t.round(6).to_string(index=False))
