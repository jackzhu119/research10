"""S326. The exact moment ceiling for bipartite context multigraphs.

Each item has two vector readings sharing its signal, one at either
endpoint of its edge. Give each context vertex an unrestricted additive
offset. Target the clean signal centered separately within every connected
component, the full jointly identifiable contrasts. Assume k does not
exceed this rank or the number of features. Then the order-k elementary
coefficient is universally unbiasedly estimable iff every component with
m items has edge connectivity >= min(m,k+1). Parallel edges count with
multiplicity. A bundle of m parallel edges automatically passes.

Proof. More generally form the incidence graph with observation edges
joining item vertices to batch vertices. The sign of the batch unknowns
can be flipped. After deleting observations, the kernel is constant on
each residual component. Only components containing items give ambiguity
on items. Thus S324 loss is the increase in the number of such components.
Equivalently check all partitions of items in an original component into
h classes. Fewest observation deletions to separate them is the sum over
batches of degree minus the largest count in one class. Each batch can
be assigned to a largest class. The requirement is cost >=2 min(k,h-1).
Losses and costs add across original components, so check separately.

In the paired case each item subdivides one context edge. A context cut
of size d<m with d<=k obstructs: completely isolate d-1 crossing items
and keep one half of the last. Attach that item to the side with no
internal item if there is such a side. Both sides then contain items.
Loss >= d for 2d-1 readings removed. Conversely suppose a component fails.
Let q item edges have both readings removed and p have just one removed.
If l groups of items remain attached to context vertices, loss q+l-1
requires p <= 2l-3 and 2q+p <= 2k-1. In particular l>=2. A parallel
bundle cannot fail since l=2 would require deleting at least one reading
from every item, and at least two half-retained items. For all other
components assume every cut has size at least k+1. Partition the contexts
according to those l groups, assigning unused contexts arbitrarily. Cross
edges have lost at least one reading. Hence l(k+1) <= 2(p+q) <= 2k+2l-4,
impossible since the difference is (l-2)(k-1)+2. For a complete crossed
grid with both dimensions >=2 the smaller dimension is the connectivity.
Thus the S317 routing sufficient range there is also necessary, even for
estimators without realized invariance.
"""
from itertools import combinations,combinations_with_replacement,product
from collections import Counter
from functools import lru_cache
from pathlib import Path
import numpy as np
import networkx as nx
import pandas as pd
from context_estimator import vertices
ROOT=Path(__file__).resolve().parents[1]
def graph(x,y):
    a,b=vertices(x,y)
    G=nx.Graph()
    G.add_weighted_edges_from((int(i),int(j),v)for(i,j),v in Counter(zip(a,b)).items())
    return G,a,b

def ceiling(x,y):
    G,a,b=graph(x,y)
    bound=len(a)-nx.number_connected_components(G)
    limiting=None
    for v in nx.connected_components(G):
        if len(v)==2:continue
        g=G.subgraph(v).copy()
        lam,(left,right)=nx.stoer_wagner(g,weight='weight')
        if lam-1<bound:
            bound=int(lam-1)
            S=np.isin(a,left);T=np.isin(b,left)
            ix=np.flatnonzero(S!=T)
            assert len(ix)==lam
            # Keep the final crossing item on the empty side, if any.
            choose_left=not np.any(S&T)
            old=int(ix[-1])
            take=list(ix[:-1])+list(ix[:-1]+len(a))
            take+=[old+len(a) if S[old]==choose_left else old]
            limiting=sorted(map(int,take))
    return bound,limiting

def components(a,b,mask):
    """Independent brute force over deleted *observations*, not items."""
    n=len(a)
    u=list(range(n+int(max(b))+1))
    def root(i):
        while u[i]!=i:i=u[i]
        return i
    for j,t in enumerate((*a,*b)):
        if not ((mask>>j)&1):
            u[root(j%n)]=root(n+t)
    return len({root(i)for i in range(n)})
def brute(a,b):
    m=len(a)
    c=components(a,b,0)
    cap=m-c
    for s in range(1,2*cap):
        for h in combinations(range(2*m),s):
            if (components(a,b,sum(1<<j for j in h))-c)*2>s:return s//2
    return cap
def partitions(n):
    if n==1:yield (0,);return
    for p in partitions(n-1):
        for j in range(max(p)+2):yield (*p,j)
@lru_cache(None)
def colors(n):
    g=np.array(list(partitions(n)),int)
    return g,g.max(1)
def partition_bound(a,b):
    """Independent enumeration of all item partitions including one-class."""
    G,a,b=graph(a,b)
    n=len(a);U,c=colors(n)
    initial=nx.number_connected_components(G)
    costs=np.zeros(len(U),int)
    for z in [a,b]:
        for h in np.unique(z):
            v=U[:,z==h]
            if v.shape[1]<=1:continue
            costs+=v.shape[1]-(v[:,:,None]==v[:,None,:]).sum(2).max(1)
    # Partitions may merge original components. The fine split by original
    # component is among these, with the same cost and at least as much loss.
    return int((costs[2*(c+1-initial)>costs]//2).min(initial=n-initial))
def check(x,y):
    G,a,b=graph(x,y)
    t,h=ceiling(a,b)
    m=len(a);rank=m-nx.number_connected_components(G)
    if h is not None:
        assert len(h)==2*t+1
        assert components(a,b,sum(1<<i for i in h))-components(a,b,0)>=t+1
    if m<=5:assert brute(a,b)==t
    if m<=9:assert partition_bound(a,b)==t
    return dict(items=m,rank=rank,ceiling=t,parts=nx.number_connected_components(G),
         vertices=len(G),first_cost=0 if h is None else len(h),brute=m<=5,partition=m<=9)
def blocks(n,edges):
    label=list(range(n))
    for i,j in edges:
        u,v=label[i],label[j]
        if u!=v:label=[u if z==v else z for z in label]
    return label
def route(x,y,ix):
    """Find two connected endpoint assignments with edge-disjoint auxiliary links.

    In a connected component each selected item must have one endpoint in
    each reconstruction. A helper outside the selection is used only via
    its two readings' difference. This search is sufficient for an exactly
    shift-invariant estimator. It does not define unbiased estimability.
    """
    a,b=vertices(x,y);pairs=list(zip(a.tolist(),b.tolist()));ix=tuple(ix)
    wanted=[pairs[i]for i in ix];other=[v for i,v in enumerate(pairs)if i not in ix]
    n=int(b.max()+1)
    # Red uses the left endpoint of the first selected edge without loss.
    for order in range(1<<len(other)):
        p=[];q=[]
        for j,h in enumerate(other):(p if (order>>j)&1 else q).append(h)
        R=blocks(n,p);B=blocks(n,q)
        l=R[wanted[0][0]];r=B[wanted[0][1]]
        ways=[]
        for i,j in wanted:
            if R[i]==l and B[j]==r:ways.append(False)
            elif R[j]==l and B[i]==r:ways.append(True)
            else:break
        if len(ways)==len(wanted):return ways,p,q
    return None
def validate(dst):
    out=[];routechecks=[]
    walked=set()
    def consider(x,y):
        a,b=vertices(x,y);m=len(a)
        keys=tuple(sorted(zip(a.tolist(),b.tolist())))
        if keys in walked:return
        walked.add(keys)
        z=check(a,b)
        out.append(z)
        if z['parts']==1 and m<=9:
            for k in range(1,min(z['ceiling'],m-1,4)+1):
                n=0;failed=0
                for ix in combinations(range(m),k+1):
                    v=route(a,b,ix);n+=1;failed+=int(v is None)
                routechecks.append(dict(items=m,k=k,tested=n,failed=failed))
    for m in range(1,9):
        for s,t in [(1,4),(2,2),(2,3),(3,3)]:
            if m<s or m<t:continue
            for u in combinations_with_replacement(range(s*t),m):
                x,y=np.divmod(u,t)
                if len(set(x))!=s or len(set(y))!=t:continue
                # Canonicalize separately within each side by sorted degree.
                if (np.diff(np.bincount(x))>0).any()or(np.diff(np.bincount(y))>0).any():continue
                consider(x,y)
    for m in range(1,10):consider(np.zeros(m,int),np.zeros(m,int))
    for s,t in [(3,3),(3,4),(4,4),(4,5),(5,5)]:
        a,b=np.divmod(np.arange(s*t),t)
        if s*t<=9:consider(a,b)
        q,h=ceiling(a,b);assert q==min(s,t)-1
    z=pd.DataFrame(out)
    z.groupby(['items','rank','ceiling','brute','partition']).size().rename('designs').reset_index().to_csv(dst/'graphs.csv',index=False)
    w=pd.DataFrame(routechecks).groupby(['items','k']).agg(cases=('tested','size'),tested=('tested','sum'),failed=('failed','sum')).reset_index()
    w.to_csv(dst/'local.csv',index=False)
    print(len(z),z.brute.sum(),z.partition.sum(),(z['parts']>1).sum(),(z.ceiling<z['rank']).sum(),w.tested.sum(),w.failed.sum())
    records=[]
    for s,t in [(2,2),(2,3),(3,3),(3,4),(4,4),(4,5),(5,5)]:
        a,b=np.divmod(np.arange(s*t),t)
        T,h=ceiling(a,b)
        records.append(dict(rows=s,columns=t,ceiling=T,first_bad_order=T+1,deleted=len(h),indices='-'.join(map(str,h))))
    pd.DataFrame(records).to_csv(dst/'obstructions.csv',index=False)
if __name__=='__main__':
    dst=ROOT/'results/S326';dst.mkdir(exist_ok=True);validate(dst)

