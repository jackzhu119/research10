"""Multiple-sensor consensus for the same baseline-corrected float32 shift."""
import numpy as np
from waveform_overlap import compatible,intervals,_closed


def filter_edges(x,edges):
    lo,hi=intervals(x)
    width=x.shape[1]
    if len(edges)==0:return edges
    mask=np.zeros(len(edges),bool)
    for q in range(0,len(edges),2048):
        chunk=edges[q:q+2048]
        i,j,t=chunk.T
        r=np.arange(width-int(t.min()))
        src=t[:,None]+r
        ix=np.minimum(src,width-1)
        a=lo[i[:,None],ix]-hi[j[:,None],r]
        b=hi[i[:,None],ix]-lo[j[:,None],r]
        L=np.max(a,where=src<width,axis=1,initial=-np.inf)
        H=np.min(b,where=src<width,axis=1,initial=np.inf)
        ok=L<H
        for h in np.flatnonzero(L==H):
            u,v,s=chunk[h]
            ok[h]=_closed(lo[u,s:],hi[u,s:],lo[v,:-s],hi[v,:-s])
        mask[q:q+len(chunk)]=ok
    return edges[mask]


def consensus(samples):
    """Match every channel, with a separate additive baseline per channel.

    Input axes are event, time, channel. The first channel tested affects
    speed only. An edge survives iff every sensor admits that same offset.
    """
    x=np.asarray(samples)
    if x.ndim!=3 or x.shape[-1]==0 or x.dtype!=np.float32 or not np.isfinite(x).all():
        raise ValueError('finite float32 array with axes event, time, channel')
    counts=np.sum(np.ptp(x,axis=1)==0,axis=0)
    order=np.argsort(counts,kind='stable')
    edges=compatible(x[:,:,order[0]])
    for h in order[1:]:
        edges=filter_edges(x[:,:,h],edges)
    return edges


def flat_intersections(x,e):
    """How many directed matches involve constant *shared* segments on both sides?"""
    if not len(e):return 0
    d=np.diff(x,axis=1)!=0
    suffix=np.logical_or.accumulate(d[:,::-1],1)[:,::-1]
    prefix=np.logical_or.accumulate(d,1)
    total=0
    for k in range(0,len(e),100000):
        i,j,t=e[k:k+100000].T
        total+=((~suffix[i,t])&(~prefix[j,x.shape[1]-t-2])).sum()
    return int(total)
