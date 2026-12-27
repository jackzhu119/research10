"""Group quotas in a flash-wise split. No physiology or target identity inputs.

For a score constant in each group, group g beating group h contributes
P_g Q_h correct pairs instead of P_h Q_g. Ranking by P_g/(P_g+Q_g)
simultaneously attains every larger term and the bound in ceiling().
The values can be inferred from known full quotas and training roles.

This bound describes within-fold, across-group AUC, not selection inside
a group. Scores using different local neighborhoods need not be constant.
"""
from fractions import Fraction
from math import comb
from collections import defaultdict
import numpy as np
from overlap_exclusion import endpoints


def ceiling(P,Q):
    P=np.asarray(P);Q=np.asarray(Q)
    if P.ndim!=1 or Q.shape!=P.shape or any(x.dtype.kind not in 'iu' or np.any(x<0)or not x.sum() for x in (P,Q)):
        raise ValueError('group counts must be nonnegative with positive class totals')
    # Sweep increasing held prevalence. Python integers avoid overflow.
    items=[(Fraction(int(p),int(p)+int(q)),int(p),int(q))for p,q in zip(P,Q)if p or q]
    a=b=t=0
    for _,p,q in sorted(items):
        t+=p*b-q*a
        a+=p;b+=q
    return .5+t/(2*a*b)


def expected(groups,n,k,q=.2):
    """Ratio of expected correct pairs to expected positive-negative pairs.

    Condition on a uniformly sampled positive and negative both belonging
    to the held fold. In different groups the remaining held counts are
    independent binomials. Same-group pairs necessarily tie.
    """
    if groups<1 or not 0<k<n or not 0<q<=1:raise ValueError('design')
    def mass(N):
        return [comb(N,i)*q**i*(1-q)**(N-i) for i in range(N+1)]
    def pmf(positive):
        out=defaultdict(float)
        for i,p in enumerate(mass(k-positive)):
            for j,r in enumerate(mass(n-k-1+positive)):
                out[Fraction(i+positive,i+j+1)]+=p*r
        return out
    a=pmf(1);b=pmf(0)
    score=less=0.
    for v in sorted(a.keys()|b.keys()):
        score+=a[v]*(less+.5*b[v])
        less+=b[v]
    return .5/groups+(1-1/groups)*score


def components(n,edges):
    i,j=endpoints(edges,n)
    parent=list(range(n))
    def root(k):
        while k!=parent[k]:
            parent[k]=parent[parent[k]]
            k=parent[k]
        return k
    for a,b in zip(i.tolist(),j.tolist()):
        p=root(a);q=root(b)
        if p!=q:parent[p]=q
    return np.array([root(i)for i in range(n)],int)


def balance(count,positive,n,k):
    if not 0<k<n:raise ValueError('fixed quota')
    count=np.asarray(count)
    positive=np.asarray(positive)
    if np.any(positive>count)or np.any(positive<0)or positive.shape!=count.shape:
        raise ValueError('inconsistent training counts')
    a=k-positive
    b=n-count
    ok=(b>0)&(a>=0)&(a<=b)
    return np.divide(a,b,out=np.full(count.shape,k/n),where=ok),~ok


def inductive(y,training,cross,m,n,k):
    """Cross edges are addressed to isolated test items. No test-test edges."""
    if y.dtype!=bool or y.ndim!=1:raise ValueError('training labels')
    g=components(len(y),training)
    rows=np.bincount(g)
    pos=np.bincount(g[y],minlength=len(rows))
    counts=np.zeros(m,int);targets=np.zeros(m,int)
    if len(cross):
        a,b=cross.T
        if cross.ndim!=2 or np.any(cross<0)or a.max()>=len(y)or b.max()>=m:raise ValueError('cross edges')
        ids=np.unique(g[a]*m+b)
        # Repeated neighbors from one component count only once.
        np.add.at(counts,ids%m,rows[ids//m])
        np.add.at(targets,ids%m,pos[ids//m])
    return balance(counts,targets,n,k)


def known(y,group_train,query,n,k):
    """Predict using group labels and training data alone."""
    if y.ndim!=1 or y.dtype!=bool or len(y)!=len(group_train):raise ValueError('training labels')
    size=int(np.max(query,initial=-1))+1
    return balance(np.bincount(group_train,minlength=size)[query],
                   np.bincount(group_train[y],minlength=size)[query],n,k)


def fit(y,e,group,fold,n,k):
    """Inductive and pre-grouped predictions for every held item."""
    i,j=endpoints(e,len(y))
    s=np.zeros((len(y),2))
    err=np.zeros_like(s,bool)
    for f in np.unique(fold):
        b=fold==f;a=~b
        tr=np.cumsum(a)-1;te=np.cumsum(b)-1
        train=a[i]&a[j]
        at=a[i]&b[j];bt=a[j]&b[i]
        links=np.column_stack((tr[np.r_[i[at],j[bt]]],te[np.r_[j[at],i[bt]]]))
        edges=np.column_stack((tr[i[train]],tr[j[train]]))
        s[b,0],err[b,0]=inductive(y[a],edges,links,int(b.sum()),n,k)
        s[b,1],err[b,1]=known(y[a],group[a],group[b],n,k)
    return s,err
