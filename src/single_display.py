"""S288b. Target-free single-visit designs and their nuisance moments."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations
from pathlib import Path
import numpy as np
import scipy.linalg as la
import pandas as pd
import sys
from oddball_design import CORE,VIS,ROOT,nominal,view,marks
from hidden_moment import Certificate,unit,mix,feasible_error
SITES='FP1 F3 F7 C3 P3 P7 O1 PZ FP2 FZ F4 F8 C4 P4 P8 O2'.split()

def segment(k,x,times):
    m=nominal(k,len(x))
    if m is not None:return m,True,True
    # Only physical letters and time. Cover as many 40-item balanced
    # segments as possible, then minimize their total physical span.
    # Resolve any exact ties deterministically but tag the ambiguity.
    candidates={}
    for start in range(len(x)-39):
        if np.all(np.bincount(x[start:start+40],minlength=5)==8):
            candidates[start]=int(times[start+39]-times[start])
    @lru_cache(None)
    def choose(i,k):
        if not k or i>len(x)-40:return (0,0),(),1
        a=choose(i+1,k)
        if i not in candidates:return a
        (n,b),z,c=choose(i+40,k-1)
        alt=((n+1,b-candidates[i]),(i,)+z,c)
        if alt[0]==a[0]:return alt[0],alt[1],a[2]+c
        return max(a,alt,key=lambda u:u[0])
    w,idx,count=choose(0,5)
    return np.array(idx,dtype=int)[:,None]+np.arange(40),False,count==1

def design(x):
    x=np.asarray(x)
    if (x.ndim!=2 or x.shape[1]!=40 or x.dtype.kind not in 'iu' or not 1<=len(x)<=5
         or x.min()<0 or x.max()>=5):raise ValueError('not a physical design')
    n=x.size;k=len(x)
    words=np.array(list(permutations(range(5),k)))
    # Every assignment is a candidate irrespective of the physical counts.
    B=(x.ravel()[:,None]==np.repeat(words.T,40,axis=0)).astype(float)
    H=np.column_stack([np.repeat(np.eye(k),40,axis=0),np.eye(5)[x.ravel()]])
    Q=la.orth(H)
    M=np.eye(n)-Q@Q.T
    U=M@B
    sizes=la.norm(U,axis=0)
    if k>=2:
        assert np.min(sizes)>0
        rays=U/sizes
        assert len(np.unique(np.round(rays.T,10),axis=0))==len(words)
    return words,B,M,U

def compact_basis(M):
    # Symmetric half-vectorization with sqrt(2) on off-diagonal entries.
    n=len(M);i,j=np.triu_indices(n);scale=np.sqrt(1+(i!=j).astype(int))
    out=np.empty((2*n-1,len(i)))
    for r in range(n):out[r]=M[r,i]*M[r,j]*scale
    for lag in range(1,n):
        b=M[:-lag].T@M[lag:]
        out[n+lag-1]=(b[i,j]+b[j,i])*scale
    return out,i,j,scale

def solve(T,G,E,F,M,i,j,scale,lag):
    # Project compact temporal patterns off the image of the nuisance
    # basis via the small Gram matrix. Check primal feasibility separately.
    n=len(M);dim=2*n-1 if lag else n
    vals,Q=la.eigh(G[:dim,:dim])
    live=vals>1.e-11*vals[-1]
    Q=Q[:,live]
    N=(F[:,:dim]@Q/vals[live])@Q.T
    W=T-N@E[:dim]
    p=mix(W@W.T)
    def unpack(v):
        x=np.empty_like(M);x[i,j]=x[j,i]=v/scale
        return x
    w=p@W
    k=unit(w);e=feasible_error(unpack(k),M,lag)
    if la.norm(w)<1.e-7 and (e>1.e-9 or (T@k).min()<0):k=np.zeros_like(k);e=0.
    q=unit(W.mean(0));z=unit(T.mean(0))
    c=Certificate(unpack(k),p,(T@k).min(),la.norm(w),unpack(q),(T@q).min(),unpack(z),(T@z).min(),int(sum(live)),e)
    if not -1.e-8<c.gap<1.e-6 or e>1.e-8:raise ArithmeticError((c.lo,c.hi,c.err))
    return c

def kernels(M,U):
    v=(U/la.norm(U,axis=0)).T
    E,i,j,s=compact_basis(M)
    T=v[:,i]*v[:,j]*s
    G=E@E.T;F=T@E.T
    return [solve(T,G,E,F,M,i,j,s,lag)for lag in (True,False)]

def geometry(base):
    out=base/'s288kernels';out.mkdir(exist_ok=True)
    rows=[]
    for _,file,q in view(base,CORE):
        _,v=marks(q,CORE)
        x=(v%10-1).reshape(5,40)
        tag=file.split('/')[0]
        words,B,M,U=design(x)
        full,diag=kernels(M,U)
        keys=dict(letters=x,full=full.kernel,mixture=full.mixture,pooled=full.pooled,
            plain=full.plain,diagonal=diag.kernel)
        np.savez_compressed(out/(tag+'.npz'),**keys)
        for k,z in [('full',full),('diagonal',diag)]:
            rows.append(dict(control=k,person=tag,signals=len(words),min_energy=(U*U).sum(0).min(),
                 lo=z.lo,hi=z.hi,gap=z.gap,err=z.err,pool=z.pooled_lo,plain=z.plain_lo,rank=z.rank))
    d=pd.DataFrame(rows)
    d.to_csv(out/'certificates.csv',index=False)
    stats=d.groupby('control').agg(records=('person','size'),signals=('signals','sum'),
         lower=('lo','min'),median=('lo','median'),highest=('hi','max'),max_gap=('gap','max'),
         error=('err','max'),pooled_min=('pool','min'),pooled_median=('pool','median'),
         min_energy=('min_energy','min'))
    stats.to_csv(ROOT/'results/S288/geometry.csv');print(stats.to_string())

def audit(base):
    rows=[]
    for k in [CORE,VIS]:
        for scope,file,q in view(base,k):
            d,v=marks(q,k)
            if len(v)<40:idx=np.empty((0,40),int);regular=False;unique=False
            else:idx,regular,unique=segment(k,v%10-1,d['sample'].to_numpy(int))
            # Only after segmentation: compare the withheld target digits.
            truth=v[idx]//10-1
            consistent=np.all(truth==truth[:,:1]) and len(set(truth[:,0]))==len(idx)
            use=unique and consistent and len(idx)>=2
            rows.append(dict(dataset=k,person=file.split('/')[0],scope=scope,regular=regular,
                 valid=use,unique=unique,consistent=consistent,segments=len(idx),n=len(v),
                 assigned=len(idx)*40,starts='|'.join(str(x)for x in idx[:,0])))
    data=base/'s288segment';data.mkdir(exist_ok=True)
    w=pd.DataFrame(rows)
    w.to_csv(data/'intervals.csv',index=False)
    m=w.groupby(['dataset','regular','valid','unique','consistent']).agg(
        records=('person','size'),blocks=('segments','sum'),total=('n','sum'),retained=('assigned','sum'))
    print(m.to_string());m.to_csv(ROOT/'results/S288/segments.csv')

if __name__=='__main__':
    d=Path(sys.argv[1])
    if sys.argv[2]=='audit':audit(d)
    if sys.argv[2]=='geometry':geometry(d)
