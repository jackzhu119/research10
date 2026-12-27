"""S489. Exact period and reconstructed order, with a defined no-order result.

The solver accepts a shuffled matrix of equal-length waveforms and a word
obtained on different recordings. No time, labels, sample index, identity,
batch position or within-file segments are part of this interface.
"""
import numpy as np
from sparse_lags import edges


def shortest_word(y):
    """Linear-time prefix function. A proper whole-record repeat is required."""
    a=np.asarray(y)
    if a.ndim!=1 or not len(a)or not np.isin(a,[0,1]).all():raise ValueError('binary series')
    prefix=np.zeros(len(a),int)
    for j in range(1,len(a)):
        i=prefix[j-1]
        while i>0 and a[j]!=a[i]:i=prefix[i-1]
        if a[j]==a[i]:i+=1
        prefix[j]=i
    period=len(a)-prefix[-1]
    if period==len(a)or len(a)%period:return None
    return a[:period].astype(np.uint8)


def common_word(sequences):
    if not len(sequences):raise ValueError('training records required')
    small=[shortest_word(v)for v in sequences]
    if small[0]is None or any(not np.array_equal(w,small[0])for w in small):
        return np.asarray([np.mean(np.concatenate(sequences))])
    return small[0]


def chronology(E,n):
    """Return a unique route only when all measured offsets agree."""
    E=np.asarray(E)
    if E.ndim!=2 or E.shape[1]!=3 or E.dtype.kind not in 'iu' or n<2:
        raise ValueError('edge list and number of rows required')
    i,j,k=E.astype(np.int64).T
    if ((i<0)|(i>=n)|(j<0)|(j>=n)|(i==j)|(k<=0)).any():
        raise ValueError('invalid positive edge')
    if len(np.unique(i*n+j))!=len(i):return None
    deg=np.bincount(j,minlength=n)
    seq=np.empty(n,int)
    adj=[{}for _ in range(n)]
    for u,v,t in zip(i,j,k):adj[u][v]=t
    for b in range(n):
        pos=np.flatnonzero(deg==0)
        if len(pos)!=1:return None
        u=int(pos[0]);seq[b]=u;deg[u]=-1
        for v in adj[u]:deg[v]-=1
    if not np.all(deg==-1):return None
    ticks=np.empty(n,np.int64);ticks[seq[0]]=0
    for u,v in zip(seq,seq[1:]):
        lag=adj[u].get(v)
        if lag is None:return None
        ticks[v]=ticks[u]+lag
    if not np.array_equal(ticks[j]-ticks[i],k):return None
    return seq,ticks


def apply_word(route,word,n):
    w=np.asarray(word)
    if w.ndim!=1 or not len(w)or not np.isfinite(w).all()or (w<0).any()or (w>1).any():
        raise ValueError('probability word')
    if route is None:return np.full(n,w.mean())
    if not np.array_equal(np.sort(route),np.arange(n)):raise ValueError('trajectory')
    ans=np.empty(n)
    ans[route]=w[np.arange(n)%len(w)]
    return ans


def forecast(waves,word):
    n=len(waves)
    E,ambiguous=edges(waves)
    rec=None if ambiguous else chronology(E,n)
    route,ticks=(None,None)if rec is None else rec
    return dict(vote=apply_word(route,word,n),route=route,ticks=ticks,
                edges=len(E),ambiguous=ambiguous)
