"""S316. Two measurements per item with unrestricted context effects.

Edges of the bipartite multigraph G are the items. Its vertices are
contexts in the two views. G is obtained by suppressing each item
vertex of degree two in the original additive design graph. Each
individual observation is one half-edge. We measure the jointly
identified part of the clean covariance: center latent items within
each connected component before forming the Gram. Assume total rank
after this centering and the ambient feature dimension are at least 2.

By S315, e2 of this Gram is universally unbiasedly estimable exactly
when each component of G is one of:
  one edge (no target), two parallel edges, or 3-edge-connected.
The condition uses edge multiplicities and is not vertex connectivity.

Proof. Under deletion, the number of directions lost from any original
component equals the number of remaining connected pieces containing
items minus one, since each remaining piece admits exactly one shift.
A bridge in a nonsingleton component permits a one-observation deletion
that separates item vertices; choose the side with a further item as
the endpoint to disconnect. In a bridgeless component of three or more
edges with a two-edge cut, delete both halves of one cut edge, isolating
its item. Disconnect the second edge on one side, leaving its item on
a side that would otherwise be empty when necessary. At least one more
item exists, hence three pieces with items. Conversely in a 3-connected
component (by edges), altering at most two edges leaves the context graph
connected and can isolate at most one item with a total of three deletions.
Changing three different edges cannot isolate any item and cannot split
the context graph into three pieces: those would require at least nine
ends across cuts but there are only six. A two-parallel-edge component
cannot lose two directions and is safe after a single deletion. Losses
add across components; affecting two requires at least four deletions.

For a stronger invariance construction use a wedge of two within-context
differences, together with an independently fitted target wedge on the
remaining events. The two differences within the first wedge may share
events because their self-wedges vanish. Check spanning, not merely
theoretical estimability. If the construction exists both terms are
unchanged at the sample level by arbitrary nuisance shifts. Failure to
span with this particular decomposition does not rule out a more general
invariant estimator.
"""
from itertools import combinations
from collections import Counter,defaultdict
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import numpy as np
from design_area import rank,loss,contexts,exterior
import networkx as nx

def vertices(x,y):
    a=np.unique(np.asarray(x),axis=0,return_inverse=True)[1].ravel()
    b=np.unique(np.asarray(y),axis=0,return_inverse=True)[1].ravel()+a.max()+1
    if len(a)!=len(b):raise ValueError('shape')
    return a,b
def classification(left,right):
    a,b=vertices(left,right)
    n=b.max()+1
    K=coo_matrix((np.ones(len(a)),(a,b)),shape=(n,n)).tocsr()
    c,lab=connected_components(K,directed=False)
    v=lab[a]
    count=np.bincount(v);num=np.bincount(lab)
    assert np.array_equal(v,lab[b])
    h=Counter()
    cols=defaultdict(list)
    for i,x,y in zip(v,a,b):
        if num[i]>2:cols[i].append((int(x),int(y)))
    for i,(m,k)in enumerate(zip(count,num)):
        if m==1:h['isolated']+=1;continue
        if k==2:
            if m==2:h['parallel']+=1
            else:h['strong']+=1
            continue
        edges=Counter(cols[i]);g=nx.Graph()
        g.add_weighted_edges_from((x,y,int(z))for (x,y),z in edges.items())
        if m<k or min(dict(g.degree(weight='weight')).values())<3:
            h['weak']+=1;continue
        value,_=nx.stoer_wagner(g,weight='weight')
        h['strong'if value>=3 else 'weak']+=1
    return dict(m=len(a),vertices=n,components=c,rank=len(a)-c,common=len(a)-n+c,
          isolated=h['isolated'],parallel=h['parallel'],strong=h['strong'],weak=h['weak'],
          possible=h['weak']==0)
def contrast_bank(x,y):
    a,b=vertices(x,y)
    levels=np.r_[a,b]
    contrasts=[]
    for j in np.unique(levels):
        contrasts.extend(combinations(np.flatnonzero(levels==j),2))
    return contrasts
def candidates(x,y):
    """First wedge of individually nuisance-free differences. Designed for small panels."""
    A,C=contexts(x,y)
    if rank(C)<2:raise ValueError('zero area')
    bank=contrast_bank(x,y)
    selected=[];basis=[]
    cache={}
    for (i,j),(s,t) in combinations(bank,2):
        h=tuple(sorted({i,j,s,t}))
        if h not in cache:cache[h]=loss(A,C,h)==0
        if not cache[h]:continue
        U=np.array([A[i]-A[j],A[s]-A[t]])
        if rank(U)<2:continue
        selected.append((i,j,s,t,h))
        basis.append(exterior(U).ravel())
    return A,C,selected,np.asarray(basis)
def strata_fit(x,y):
    A,C,chosen,B=candidates(x,y)
    if not chosen:raise ValueError('no candidates')
    T=exterior(C)
    if rank(np.vstack([B,T]))!=rank(B):raise ValueError('incomplete span')
    w=np.linalg.lstsq(B.T,T.T,rcond=None)[0]
    if not np.allclose(B.T@w,T.T,atol=1e-10,rtol=1e-10):raise ArithmeticError('conditioning')
    ans=[]
    for q,(i,j,s,t,h)in enumerate(chosen):
        v=np.delete(np.arange(len(A)),h)
        P=C@np.linalg.pinv(A[v])
        if not np.allclose(P@A[v],C,atol=1e-10):raise ArithmeticError('conditioning')
        ans.append((i,j,s,t,v,P,w[q]))
    return ans
def strata_area(plan,Y):
    Y=np.asarray(Y,float);v=np.zeros(Y.shape[:-2])
    for i,j,s,t,h,P,B in plan:
        z=P@Y[...,h,:]
        a=np.einsum('...jp,...p->...j',z,Y[...,i,:]-Y[...,j,:])
        b=np.einsum('...jp,...p->...j',z,Y[...,s,:]-Y[...,t,:])
        u,w=np.triu_indices(len(P),1)
        v+=((a[...,u]*b[...,w]-a[...,w]*b[...,u])@B)
    return v
def grid(s,t):return np.repeat(np.arange(s),t),np.tile(np.arange(t),s)
def schedules(n=7):
    """Unique edge-multiplicity matrices up to permutations, sides at most three."""
    from itertools import combinations_with_replacement,permutations
    for r in range(1,4):
        for t in range(r,4):
            seen=set()
            maps=np.unique([np.arange(r*t).reshape(r,t)[np.ix_(p,q)].ravel()
                 for p in permutations(range(r))for q in permutations(range(t))],axis=0)
            for k in range(max(3,t),n+1):
                for ix in combinations_with_replacement(range(r*t),k):
                    u=np.asarray(ix)
                    x,y=u//t,u%t
                    if len(set(x))<r or len(set(y))<t:continue
                    freq=np.bincount(u,minlength=r*t).astype('u1')
                    key=min(f.tobytes()for f in freq[maps])
                    if key in seen:continue
                    seen.add(key)
                    yield x,y

