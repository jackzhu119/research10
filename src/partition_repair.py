"""Repair repeated identities in three equal rounds of a flash speller.

Supply only the n*3 by n**2 incidence matrix. Rows are flashes. Each
n-row round is a partition, each flash lights n keys. Keep the first two
rounds exactly. Every final round assignment cost counts a *key*, not
two edited bits. This does not estimate neural responses to a new board.

We require all keys with the same two prior slots to use different final
slots. Such a completion always exists: order keys by the two prior
slots and assign final slots cyclically. Each common prefix contains at
most n keys. To change as little as possible use an integral transport:

 source -> key -> (prefix,new slot) -> (second slot,new slot)
        -> final slot -> sink

Each prefix-slot arc has capacity one. Each final slot accepts n keys.
At each transition, units up to the original count cost zero. Excess
costs one per unit (= half the total L1 discrepancy). A lexicographic
integer objective minimizes changed keys, transition discrepancy, then
total slot displacement. Unused forward arcs and used reverse arcs form
the residual graph. A nonnegative reduced cost on all of them certifies
global optimality, also when the initial requirements fix transitions.

To keep all second-to-third transition counts, for each second slot the
remaining matrix must be binary with prescribed first/last multiplicities.
Gale-Ryser inequalities give necessary and sufficient feasibility, with
a concrete witness for each failure. No labels or physiological thresholds.
"""
from dataclasses import dataclass
import heapq
import numpy as np


@dataclass(frozen=True)
class Repair:
    layout:np.ndarray
    changed:int
    transitions:int
    movement:int
    objective:int
    min_reduced_cost:int
    fixed_feasible:bool


def slots(layout):
    a=np.asarray(layout)
    if a.ndim!=2 or a.dtype.kind not in 'biuf' or a.shape[0]%3:
        raise ValueError('three equal rounds of binary flashes required')
    n=len(a)//3
    if n<2 or a.shape[1]!=n*n or not np.isin(a,[0,1]).all():
        raise ValueError('expected 3n rows and n^2 symbol columns')
    m=a.reshape(3,n,n*n)
    if not (m.sum(1)==1).all()or not (a.sum(1)==n).all():
        raise ValueError('each round must be an equal partition of keys')
    return m.argmax(1)


def incidence(z,n):
    return (np.asarray(z)[:,None,:]==np.arange(n)[None,:,None]).reshape(3*n,n*n).astype('u1')


def latin(n=6):
    """Comparator for a complete redesign with pairwise distance >= 4."""
    if not isinstance(n,int)or n<2:raise ValueError('n >= 2')
    r,c=divmod(np.arange(n*n),n)
    return incidence(np.array([r,c,(r+c)%n]),n)


def obstacles(layout):
    """Return zero-based second slot, row-prefix size, demand and capacity."""
    x,y,t=slots(layout)
    n=len(layout)//3
    failures=[]
    for j in range(n):
        rows=sorted(np.bincount(x[y==j],minlength=n),reverse=True)
        col=np.bincount(t[y==j],minlength=n)
        for k in range(1,n+1):
            demand=int(sum(rows[:k]))
            capacity=int(np.minimum(k,col).sum())
            if demand>capacity:failures.append((j,k,demand,capacity))
    return failures


def edits(layout,new):
    x,y,t=slots(layout);xx,yy,v=slots(new)
    if not np.array_equal(x,xx)or not np.array_equal(y,yy):
        raise ValueError('first two rounds must be fixed')
    n=len(layout)//3
    if len(np.unique((x*n+y)*n+v))!=n*n:
        raise ValueError('final keys still ambiguous')
    def margins(k):return np.bincount(y*n+k,minlength=n*n)
    excess=int(np.maximum(0,margins(v)-margins(t)).sum())
    return int((t!=v).sum()),excess,int(abs(t-v).sum())


def _flow(graph,count):
    """Integral successive shortest paths, then check residual feasibility."""
    size=len(graph);price=[0]*size
    for _ in range(count):
        visit=[None]*size
        best=[None]*size;best[0]=0
        heap=[(0,0)]
        while heap:
            dist,u=heapq.heappop(heap)
            if best[u]!=dist:continue
            for edge in graph[u]:
                v,capacity,cost,rev=edge
                if not capacity:continue
                delta=cost+price[u]-price[v]
                if delta<0:raise ArithmeticError('negative reduced cost')
                c=dist+delta
                if best[v] is None or c<best[v]:
                    best[v]=c;visit[v]=(u,edge)
                    heapq.heappush(heap,(c,v))
        if best[1] is None:raise ValueError('infeasible flow')
        m=max(d for d in best if d is not None)
        for u,d in enumerate(best):price[u]+=m if d is None else d
        v=1
        while v!=0:
            u,e=visit[v]
            e[1]-=1;graph[v][e[3]][1]+=1
            v=u
    low=min(cost+price[u]-price[v]for u,row in enumerate(graph)
            for v,cap,cost,rev in row if cap)
    if low<0:raise ArithmeticError('suboptimal residual')
    return low


def repair(layout,fixed=False):
    """If fixed=True, demand the exact transition table or raise ValueError."""
    x,y,t=slots(layout)
    n=len(layout)//3;count=n*n
    feasible=not obstacles(layout)
    if fixed and not feasible:raise ValueError('transition constraints infeasible, see obstacles')
    step=1+count*(n-1)
    edit=(count+1)*step
    graph=[[],[]]
    registry={}
    def id_(name):
        if name not in registry:
            registry[name]=len(graph);graph.append([])
        return registry[name]
    arcs=[]
    def link(a,b,capacity=1,cost=0):
        c=[b,int(capacity),int(cost),len(graph[b])]
        d=[a,0,-int(cost),len(graph[a])]
        graph[a].append(c);graph[b].append(d)
        arcs.append((a,b,c,int(capacity)))
        return c
    choices=[]
    for i,(a,b,o)in enumerate(zip(x,y,t)):
        h=id_(('key',i))
        link(0,h)
        choices.append([link(h,id_(('prefix',a,b,k)),1,
                     int(o!=k)*edit+abs(k-int(o)))for k in range(n)])
    for a,b in sorted(set(zip(x,y))):
        for k in range(n):link(id_(('prefix',a,b,k)),id_(('transition',b,k)))
    for b in range(n):
        for k in range(n):
            h=id_(('transition',b,k));l=id_(('last',k))
            m=int(((y==b)&(t==k)).sum())
            if m:link(h,l,m)
            if not fixed:link(h,l,n,step)
    for k in range(n):link(id_(('last',k)),1,n)
    low=_flow(graph,count)
    chosen=np.array([[e[1]==0 for e in row]for row in choices])
    if not(chosen.sum(1)==1).all():raise ArithmeticError('missing key assignment')
    new=incidence(np.stack([x,y,chosen.argmax(1)]),n)
    e,f,g=edits(layout,new)
    obj=edit*e+step*f+g
    balance=np.zeros(len(graph),int)
    cost=0
    for a,b,row,cap in arcs:
        sent=cap-row[1]
        if not 0<=sent<=cap:raise ArithmeticError('violated capacity')
        balance[b]+=sent;balance[a]-=sent;cost+=sent*row[2]
    if cost!=obj or balance[0]!=-count or balance[1]!=count or balance[2:].any():
        raise ArithmeticError('inconsistent transport')
    if fixed and f:raise ArithmeticError('changed transition')
    return Repair(new,e,f,g,obj,low,feasible)
