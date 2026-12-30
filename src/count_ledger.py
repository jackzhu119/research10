"""Diagnostic for stored flash scores on complete, fixed-quota repetitions.

Use one file/session per call. The input includes assessment labels. No EEG
or original scores before an overlay are required for the diagnostic. Do not
report its numerical value as deployment accuracy, or apply it to arbitrary
feature leakage. See the conditions in the project protocol and tests.
"""
from functools import lru_cache
from fractions import Fraction
from math import comb
import numpy as np
from stratified_risk import falling,picks


@lru_cache(None)
def chance(cycles,n,k,folds,scheme):
    """Pair inclusion probabilities, conditional on a fixed design and roles.

    Return P(same fold) and P(same two remaining totals | same fold, two
    different repetitions). Same-repetition pairs always have equal totals.
    """
    if (any(type(x)!=int for x in (cycles,n,k,folds))or cycles<2 or
          not 0<k<n<=64 or not 2<=folds<=n*cycles):
        raise ValueError('Bad design dimensions')
    N=n*cycles
    if scheme=='stratified':
        P=k*cycles
        M=N-P
        if P%folds or M%folds:raise ValueError('Need equal-size class folds')
        r,a=picks(P-1,P//folds-1,k-1,k)
        s,b=picks(M-1,M//folds-1,n-k,n-k-1)
        u=sum(t for i,j,t in r if i+1==j)
        v=sum(t for i,j,t in s if i==j+1)
        return Fraction(1,folds),Fraction(u*v,a*b)
    if scheme!='fixed' or N%folds or N//folds<2:raise ValueError('Need equal total fold sizes')
    h=N//folds
    value=0
    for i in range(1,k+1):
        for j in range(1,n-k+1):
            configurations=comb(k-1,i-1)*comb(n-k,j)*comb(k,i)*comb(n-k-1,j-1)
            value+=configurations*falling(h-2,2*(i+j)-2)*falling(N-h,2*n-2*(i+j))
    return Fraction(h-1,N-1),Fraction(value,falling(N-2,2*n-2))


def pairs(y,score,stratum):
    """Return positive-negative pairs, strict wins, and ties as integers."""
    if not len(y):return np.zeros(3,dtype=np.int64)
    q=np.lexsort((score,stratum))
    y=y[q];x=score[q];g=stratum[q]
    start=np.r_[0,np.flatnonzero(g[1:]!=g[:-1])+1,len(y)]
    block=np.r_[0,np.flatnonzero((g[1:]!=g[:-1])|(x[1:]!=x[:-1]))+1,len(y)]
    neg=np.r_[0,np.cumsum(y==0,dtype=np.int64)]
    m=np.diff(neg[start])
    total=m@(np.diff(start)-m)
    b=np.diff(neg[block])
    pos=np.diff(block)-b
    base=np.repeat(neg[start[:-1]],np.diff(start))
    wins=pos@(neg[block[:-1]]-base[block[:-1]])
    ties=pos@b
    if not 0<=wins<=wins+ties<=total:raise ArithmeticError('Invalid pair counts')
    return np.array([total,wins,ties],dtype=np.int64)


def rate(row):
    return float((row[1]+.5*row[2])/row[0])if row[0]else float('nan')


def encode(v):
    a=np.asarray(v)
    if a.ndim!=1 or a.dtype.kind not in 'uiU':raise ValueError('Use integer or string IDs')
    return np.unique(a,return_inverse=True)[1].astype(np.int64)


def remaining(train,repetition,cycles,n,k):
    """The only label input to this calculation is a vector with test rows masked."""
    a=np.asarray(train)
    if a.dtype.kind!='i' or not np.isin(a,[-1,0,1]).all():raise ValueError('Use -1 for hidden rows')
    r=k-np.bincount(repetition[a==1],minlength=cycles)
    s=n-k-np.bincount(repetition[a==0],minlength=cycles)
    if min(r.min(),s.min())<0:raise ValueError('Impossible training totals')
    hidden=repetition[a==-1]
    return r[hidden],s[hidden]


class Ledger:
    def __init__(self,y,fold,repetition,n,k,scheme=None):
        """Validate complete repetitions. Pass scheme only for the stated randomization."""
        a=np.asarray(y)
        if (type(n)!=int or type(k)!=int or not 0<k<n<=64 or a.ndim!=1 or
            a.dtype.kind not in 'bui' or len(a)<2*n or len(a)%n or not np.isin(a,[0,1]).all()):
            raise ValueError('Binary roles in at least two whole repetitions required')
        self.y=y=a.astype(np.int64,copy=True)
        self.f=f=encode(fold)
        self.c=c=encode(repetition)
        if not c.shape==f.shape==y.shape:raise ValueError('Unaligned columns')
        C=self.cycles=len(y)//n
        F=int(f.max())+1
        if (F<2 or len(np.bincount(c))!=C or (np.bincount(c)!=n).any() or
            (np.bincount(c,weights=y)!=k).any()):raise ValueError('Incomplete repetitions or missing folds')
        self.total=C*C*k*(n-k)
        self.prob=None
        if scheme is not None:
            self.prob=chance(C,n,k,F,scheme)
            if (np.bincount(f)*F!=len(y)).any():raise ValueError('Wrong fold sizes for this scheme')
            if scheme=='stratified'and (np.bincount(f,weights=y)*F!=k*C).any():
                raise ValueError('Wrong class counts for this scheme')
        self.r=r=np.empty_like(y)
        self.s=s=np.empty_like(y)
        for j in range(F):
            te=f==j
            r[te],s[te]=remaining(np.where(te,-1,y),c,C,n,k)
        if not np.all(r+s>0):raise ValueError('Missing held totals')
        self.certain=(r==0)|(s==0)
        self.group=(f*(k+1)+r)*(n-k+1)+s
        self.repeat=f*C+c
        self.q=r/(r+s)

    def evaluate(self,score):
        """Reject empty matched support. 'weighted' uses known design probabilities.

        All unweighted comparisons are pooled across folds with equal weight
        per pair. Only compare within fold, never across fitted fold scores.
        """
        x=np.asarray(score)
        if x.shape!=self.y.shape or x.dtype.kind not in 'fiub' or np.isnan(x).any():
            raise ValueError('Provide one valid real score per row')
        y=self.y
        m=~self.certain
        all_pairs=pairs(y,x,self.f)
        drop=pairs(y[m],x[m],self.f[m])
        cond=pairs(y[m],x[m],self.group[m])
        same=pairs(y[m],x[m],self.repeat[m])
        cross=cond-same
        assert 0<=cross[1]<=cross[1]+cross[2]<=cross[0]
        assert all_pairs[0]>=drop[0]>=cond[0]>=same[0]
        ok=bool(same[0]and cross[0])
        result=dict(status='supported'if ok else'insufficient',forced=int((~m).sum()),
                    plain=rate(all_pairs),omit=rate(drop),matched=rate(cond),within=rate(same),
                    between=rate(cross),estimate=(rate(same)+(self.cycles-1)*rate(cross))/self.cycles
                    if ok else float('nan'),weighted=float('nan'))
        if self.prob is not None and self.prob[1]:
            a,b=map(float,self.prob)
            def center(w):return w[1]+.5*(w[2]-w[0])
            result['weighted']=float(.5+(center(same)+center(cross)/b)/(self.total*a))
        for name,row in [('plain',all_pairs),('omit',drop),('within',same),('between',cross)]:
            result.update({name+'_'+k:int(v)for k,v in zip(('pairs','wins','ties'),row)})
        return result


def audit(y,score,fold,repetition,n,k,scheme=None):
    return Ledger(y,fold,repetition,n,k,scheme).evaluate(score)
