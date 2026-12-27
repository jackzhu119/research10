"""Inductive overlap exclusion probe and exact random-split opportunity.

This probe assumes each true connected component contains at most one
positive. Use it to audit an evaluation, not to diagnose patients. Only
edges inside the training data may propagate a positive label.
"""
import numpy as np


def endpoints(edges,n):
    x=np.asarray(edges)
    if x.ndim!=2 or x.shape[1]not in (2,3)or x.dtype.kind not in 'iu':
        raise ValueError('use an integer edge table with two or three columns')
    if x.size and (x[:,:2].min()<0 or x[:,:2].max()>=n or (x[:,0]==x[:,1]).any()):
        raise ValueError('invalid edge')
    return x[:,0].astype(int),x[:,1].astype(int)


def anchors(y_train,edges):
    """Return training rows in components containing a positive training event."""
    y=np.asarray(y_train)
    if y.ndim!=1 or y.dtype!=bool:raise ValueError('boolean training roles required')
    a,b=endpoints(edges,len(y))
    parent=list(range(len(y)))
    def root(i):
        while i!=parent[i]:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    for i,j in zip(a.tolist(),b.tolist()):
        p,q=root(i),root(j)
        if p!=q:parent[p]=q
    lab=np.fromiter((root(i)for i in range(len(y))),dtype=int,count=len(y))
    contains=np.zeros(len(y),bool)
    contains[lab[y]]=True
    return contains[lab]


def query_edges(train_roles,train_edges,pairs,n_test):
    """Only (train, test) edges are admissible, each test queried in isolation."""
    reached=anchors(train_roles,train_edges)
    x=np.asarray(pairs)
    if x.ndim!=2 or x.shape[1]!=2 or x.dtype.kind not in 'iu' or n_test<0:
        raise ValueError('expected integer (training index, query index) pairs')
    a,b=x.T
    if len(x)and (x.min()<0 or a.max()>=len(train_roles)or b.max()>=n_test):raise ValueError('pair bounds')
    # Outputs: exposed, direct positive neighbour, positive via training components.
    u=np.zeros((n_test,3),bool)
    u[b,0]=True
    u[b[train_roles[a]],1]=True
    u[b[reached[a]],2]=True
    return u


def folds(y,edges,part):
    """Cross-fitted indicators. The inner scorer never receives held labels."""
    n=len(y)
    part=np.asarray(part)
    if part.shape!=(n,)or part.dtype.kind not in 'iu':raise ValueError('fold vector')
    a,b=endpoints(edges,n)
    output=np.zeros((n,3),bool)
    for k in np.unique(part):
        held=part==k
        source=~held
        train_index=np.cumsum(source)-1
        test_index=np.cumsum(held)-1
        both=source[a]&source[b]
        train=train_index[np.column_stack((a[both],b[both]))]
        first=source[a]&held[b];second=held[a]&source[b]
        cross=np.column_stack((train_index[np.r_[a[first],b[second]]],test_index[np.r_[b[first],a[second]]]))
        output[held]=query_edges(y[source],train,cross,int(held.sum()))
    return output


def probability(distances,span,train_probability):
    """Exact chance to reach a training positive from a held negative.

    Supply ordered absolute distances along the interval from the query
    through the single positive, including both endpoints. Each later
    event belongs to training independently. For equal-width windows,
    latest reachable event dominates earlier ones on the same side.
    """
    t=np.asarray(distances)
    p=train_probability
    if t.ndim!=1 or len(t)<2 or t[0]!=0 or not np.all(np.diff(t)>0) or not np.isfinite(t).all():
        raise ValueError('increasing finite distances beginning at zero')
    if not 0<=p<=1 or not 0<=span<np.inf:raise ValueError('invalid split or support')
    mass={0:1.}
    for x in t[1:]:
        active={s:v for s,v in mass.items()if x-s<=span}
        mass={s:(1-p)*v for s,v in active.items()}
        mass[x]=p*sum(active.values())
    return mass[t[-1]]


def predicted(ticks,group,roles,span,k):
    """Expected per-negative exclusion probability for independent event folds."""
    x=np.asarray(ticks);g=np.asarray(group);y=np.asarray(roles)
    if k<2 or len(x)!=len(g)or len(y)!=len(g)or y.dtype!=bool or np.any(np.diff(x)<=0):
        raise ValueError('invalid chronology or labels')
    if len(x)>1 and np.any((np.diff(g)!=0)&(np.diff(x)<=span)):
        raise ValueError('component boundaries do not separate overlap')
    u=np.zeros(len(x))
    for a in np.unique(g):
        ix=np.flatnonzero(g==a)
        pos=ix[y[ix]]
        if not len(pos):continue
        if len(pos)>1:raise ValueError('two marked events')
        j=int(pos[0])
        for i in ix:
            if i==j:continue
            d=x[i:j+1]-x[i] if i<j else x[i]-x[j:i+1][::-1]
            u[i]=probability(d,span,1-1/k)
    return u
