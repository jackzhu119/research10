"""Recover a unique connected partition of a tree at fixed, known unit size.

This is a structural check on a proposed tree, never proof of group identity.
It is valid only with a known constant unit size and no missing events.
"""
import numpy as np


def fixed_units(edges,size):
    """Return a vector of component IDs, or None if no valid partition exists.

    An edge that crosses groups separates two unions of full groups. If it
    stays in a group, that one group contributes between one and size-1
    vertices to each side, all other groups contributing zero modulo size.
    Hence every cut is forced. Check the sizes, since the forced cuts alone
    need not be sufficient. Linear in the number of vertices.
    """
    e=np.asarray(edges)
    if e.ndim!=2 or e.shape[1]!=2 or e.dtype.kind not in 'iu':
        raise ValueError('Need integer tree edges with two columns')
    n=len(e)+1
    if type(size)!=int or size<1:raise ValueError('Known positive integer size required')
    if (e<0).any()or(e>=n).any():raise ValueError('Use vertex indices 0 to n-1')
    nbr=[[]for _ in range(n)]
    for u,v in e:
        if u==v:raise ValueError('Self loop')
        nbr[u].append(v);nbr[v].append(u)
    parent=np.full(n,-1,dtype=int)
    parent[0]=0;order=[0]
    for u in order:
        for v in nbr[u]:
            if v==parent[u]:continue
            if parent[v]!=-1:raise ValueError('Tree has a repeated edge or a cycle')
            parent[v]=u;order.append(v)
    if len(order)!=n:raise ValueError('Disconnected input')
    if n%size:return None
    sub=np.ones(n,dtype=int)
    for u in order[:0:-1]:sub[parent[u]]+=sub[u]
    group=np.zeros(n,dtype=int)
    label=0
    for u in order[1:]:
        if sub[u]%size:group[u]=group[parent[u]]
        else:
            label+=1;group[u]=label
    return group if np.all(np.bincount(group)==size)else None
