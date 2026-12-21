"""S127. Relative pair orientations under prescribed, equal within-pair exposure.

Observing a generic analog update at half-pair j determines all parities
z_i XOR z_j for i in the displaced age band (S126). Equal parity on all
these edges implies equal longitudinal moment coefficients. The converse
follows by restricting a coefficient row to the two timestamp sets of each
pair. Along any path, parities add mod 2. One arbitrary orientation per
connected component is both necessary and sufficient. M-c bits are visible
under independent fair assignments. Values of c do not count digital ties.

Constant exposures. At n >= L the band covers only the preceding pair.
At 0 < n < L, write L=q*n+r. If r=0 the edges are j to j-q starting
at j=q (indices start at zero). Hence c=min(q,M). If r>0 edges go from
j to j-q and j-q-1 starting at j=q+1. When M>=q+2, all nodes [0,M-q)
are connected by the resulting adjacent links. All nodes [q+1,M) touch
that component. The intervening isolated nodes [M-q,q+1), if any, matter:
a nonzero remainder alone is insufficient with fewer than 2q+1 pairs.
Consequently c=M for M<=q+1, otherwise 1+max(0,2q+1-M).
"""
from itertools import product
from functools import lru_cache
import numpy as np
from equal_packets import affected

def graph(lengths,L,missing=()):
    past=0;rows={}
    for j,n in enumerate(lengths):
        if past>=L and j not in missing:
            rows[j]=tuple(affected(lengths[:j],n,L))
        past+=n
    return rows

def components(M,rows):
    parent=list(range(M))
    def root(j):
        while parent[j]!=j:
            parent[j]=parent[parent[j]]
            j=parent[j]
        return j
    for j,older in rows.items():
        for i in older:
            a=root(i);b=root(j)
            parent[max(a,b)]=min(a,b)
    return tuple(root(j) for j in range(M))

def constant(M,n,L):
    q,r=divmod(L,n)
    if q==0:return min(M,1)
    if r==0:return min(M,q)
    if M<=q+1:return M
    return 1+max(0,2*q+1-M)

def analog(M,rows,relative):
    """Return component roots and one assignment. Each component can be flipped."""
    adjacency=[[] for _ in range(M)]
    for j,older in rows.items():
        for i,r in zip(older,relative[j],strict=True):
            adjacency[i].append((j,r));adjacency[j].append((i,r))
    origin=[-1]*M;sign=[0]*M
    for j in range(M):
        if origin[j]>=0:continue
        origin[j]=j;stack=[j]
        while stack:
            u=stack.pop()
            for v,r in adjacency[u]:
                implied=sign[u]^int(r)
                if origin[v]>=0:
                    if sign[v]!=implied:raise ArithmeticError('Contradictory observations')
                else:
                    sign[v]=implied
                    origin[v]=j;stack.append(v)
    return tuple(origin),tuple(sign)

def position(a,b,x,speed=54.6):
    m=(a.mean()+b.mean())/2
    v=.5*((a@a)/len(a)+(b@b)/len(b))-m*m
    if v<=0:raise ValueError('Degenerate moment state')
    return 2047.5+speed*(x-m)/np.sqrt(v)

def candidates(pair_inputs,L,j,older):
    """No sign arguments. Compare all visible relative orientations at a half-pair."""
    tail=[];size=0
    for i in range(j-1,-1,-1):
        tail.append(i);size+=len(pair_inputs[i][0])
        if size>=L:break
    tail.reverse()
    y=pair_inputs[j][0];x=pair_inputs[j][1][0]
    out={}
    for r in product((0,1),repeat=len(older)):
        order=dict(zip(older,r,strict=True))
        a=np.concatenate([pair_inputs[i][order.get(i,0)] for i in tail]+[y])[-L:]
        b=np.concatenate([pair_inputs[i][1-order.get(i,0)] for i in tail])[-L:]
        out[r]=position(a,b,x)
    return out

def display(u):return int(np.floor(max(204.75,min(3890.25,u))))

@lru_cache(maxsize=4)
def arena(M):
    """Set of all orientations with first pair fixed to zero to remove the global flip."""
    if not 1<=M<=22:raise ValueError('Explicit enumeration supports 1 to 22 pairs')
    size=1<<(M-1);full=(1<<size)-1
    flags=[0]
    for j in range(1,M):
        width=1<<(j-1)
        if width<8:
            byte={1:170,2:204,4:240}[width]
            flag=int.from_bytes(bytes([byte])*((size+7)//8),'little')&full
        else:
            flag=int.from_bytes((bytes(width//8)+bytes([255])*(width//8))*(size//(2*width)),'little')
        flags.append(flag)
    return full,tuple(flags)

def integer(M,rows,images,observed):
    """Exact set intersection at native screen precision, keeping every tie."""
    full,flags=arena(M);remaining=full
    for j,older in rows.items():
        accept=0
        for r,w in images[j].items():
            if display(w)!=observed[j]:continue
            keep=full
            for i,f in zip(older,r,strict=True):
                mask=flags[i]^flags[j]
                keep&=mask if f else full^mask
            accept|=keep
        remaining&=accept
    if not remaining:return 0,0,0
    anchor=sum(not (remaining&v) or not (remaining&(full^v)) for v in flags)
    return remaining.bit_count(),anchor,remaining
