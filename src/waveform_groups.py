"""Find candidate evaluation groups in shuffled, filtered EEG epochs.

Use only within one recording. Supply the true number of intended groups K.
No labels, clocks, raw run, class, fold or stimulus codes enter the algorithm.
The output is a proposal, not a certificate of physical separation. Even pure
noise produces K groups. Verify against original trial IDs and raw times.
"""
import numpy as np


def _unit(z):
    z=z-z.mean(-1,keepdims=True)
    z=z.reshape(len(z),-1)
    scale=np.sqrt(np.einsum('ij,ij->i',z,z))
    active=scale>0
    z[active]/=scale[active,None]
    z[~active]=0.
    return z,active


def affinities(epochs,lagged=True):
    """Best lagged correlation over both directions with >= half overlap.

    A separate time mean is removed per electrode on the two overlapping
    intervals. Cosine after flattening all channels keeps their relative scale.
    Rows of identical resolution, the same reference and channel order are
    required. Exact O(n^2) memory; process sessions separately.
    """
    v=np.asarray(epochs)
    if (v.ndim!=3 or not v.size or v.shape[-1]<6 or v.dtype.kind not in 'fiu' or
        type(lagged)!=bool or not np.isfinite(v).all()):
        raise ValueError('Need finite epochs by channel by sample')
    n,_,w=v.shape
    if n>12000:raise ValueError('Dense similarity memory limit: split by recording')
    # One positive scale factor per epoch prevents overflow and preserves cosine.
    v=np.asarray(v,dtype=np.float64)
    scale=abs(v).max((1,2));v=v/np.where(scale>0,scale,1.)[:,None,None]
    best=np.full((n,n),-1.)
    for h in range(1,w//2+1)if lagged else [0]:
        x,a=_unit(v[:,:,h:])
        y,b=_unit(v[:,:,:w-h])if h else (x,a)
        for j in range(0,n,384):
            r=slice(j,min(n,j+384))
            m=x[r]@y.T
            m[~a[r],:]=-1.
            m[:,~b]=-1.
            np.maximum(best[r],m,out=best[r])
    # Symmetrize by row, without a second full matrix.
    for i in range(n):
        t=np.maximum(best[i,i+1:],best[i+1:,i])
        best[i,i+1:]=t;best[i+1:,i]=t
    np.minimum(best,1.,out=best)
    np.fill_diagonal(best,-np.inf)
    return best


def tree(a):
    """Maximum spanning tree, deterministic Prim implementation."""
    n=len(a)
    if not n or a.shape!=(n,n)or not np.isneginf(a.diagonal()).all():
        raise ValueError('Need an affinity matrix with diagonal set to negative infinity')
    reached=np.zeros(n,dtype=bool);reached[0]=True
    src=np.zeros(n,dtype=np.int32)
    key=a[0].copy()
    edges=np.empty((n-1,2),np.int32);weight=np.empty(n-1)
    for j in range(n-1):
        k=int(key.argmax())
        if not np.isfinite(key[k]):raise ValueError('Invalid or disconnected affinity matrix')
        edges[j]=src[k],k
        weight[j]=key[k]
        reached[k]=True;key[k]=-np.inf
        prefer=(a[k]>key)&~reached
        src[prefer]=k;key[prefer]=a[k,prefer]
    ix=np.argsort(-weight,kind='stable')
    return edges[ix],weight[ix]


def cut(edges,k):
    """Maximum-spacing K-clustering on edges sorted by decreasing affinity."""
    n=len(edges)+1
    if type(k)!=int or not 1<=k<=n:
        raise ValueError('Set the known number of groups from 1 to the number of epochs')
    g=np.arange(n)
    for a,b in edges[:n-k]:
        x,y=g[a],g[b]
        if x==y:raise ValueError('Invalid tree')
        g[g==max(x,y)]=min(x,y)
    _,ix=np.unique(g,return_inverse=True)
    return ix.ravel()


def plan(labels,folds):
    """Large intact groups first. Equal sizes are broken by anonymous row."""
    g=np.asarray(labels)
    if g.ndim!=1 or g.dtype.kind not in 'iu'or not len(g)or type(folds)!=int or folds<2:
        raise ValueError('Give integer group ids and at least two folds')
    _,pos,ids,count=np.unique(g,return_index=True,return_inverse=True,return_counts=True)
    if len(count)<folds:raise ValueError('Fewer groups than requested folds')
    dest=np.empty(len(count),int);size=np.zeros(folds,int)
    for k in np.lexsort((pos,-count)):
        f=int(size.argmin());dest[k]=f;size[f]+=count[k]
    return dest[ids.ravel()]


def propose(epochs,groups,folds=5,lagged=True):
    """Only calculate a candidate grouping. The user must know group count."""
    if type(groups)!=int or type(folds)!=int or not 2<=folds<=groups<=len(epochs):
        raise ValueError('Need known group count >= requested fold count')
    ed,wt=tree(affinities(epochs,lagged))
    label=cut(ed,groups)
    return dict(group=label,fold=plan(label,folds),edges=ed,weight=wt)
