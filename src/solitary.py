"""S170. One unequal pair, any subset of closed reads.

Let k be the exceptional pair, its long and short writes of lengths p>q.
Use the sign of the long write as the reference. Each other pair i
contributes n_i samples to each queue, regardless of its orientation.
For an observation after pair t>=k, H=sum_{i<k} n_i, R=sum_{k<i<=t} n_i.
Each queue contributes weight 1/(2d) on the last d=min(number written,L)
samples except that the most recent sample has weight zero if d<L.

* H+R+q<L. The shorter queue is underfilled. Denominators differ. Each
  equal pair except possibly the newest contributes a positive term to
  the short queue, hence its orientation is known by inspection. If the
  newest pair is equal with unit length and the long queue is also short,
  both writes have zero weight. Flipping just that pair changes nothing.
  When the long queue is full it retains its newest write even in this
  case, which again distinguishes the orientation.
* H+R+q>=L. Now all positive weights are equal. The most recent R
  samples per sign enter with equal age on both sides, so the signs of
  the post-k pairs disappear. The long and short writes themselves are
  always assigned fixed roles, and as physical packets cannot change.
  Of the history strictly older than k, the two queues keep respectively
  u=max(0,L-R-p) and v=max(0,L-R-q) samples. A pair has distinguishable
  signs iff its two age intervals (identical prior to k) intersect [u,v).
  For each such pair the physical timestamp with positive weight in that
  band is on the side of the short write. Both directions are necessary.
* At t<k every pair has identical weights for both orientations (S126).

Thus the entire coefficient partition is projection onto those relative
bits. A collection of observations takes the union of the bit sets because
the same long-write sign is used throughout. Equal coefficient vectors
imply equality of moments for every input. Distinct vectors yield distinct
means off a finite union of hyperplanes. No digital precision is assumed.
"""

def exposed(lengths,k,L,t):
    """Return a bit mask indexed by pair, excluding the reference."""
    if not (2<=L and 0<=k<len(lengths) and 0<=t<len(lengths)):raise ValueError('Invalid index or capacity')
    a,b=lengths[k]
    p,q=max(a,b),min(a,b)
    if p==q or q<1 or any(x<1 or (x!=y and j!=k) for j,(x,y) in enumerate(lengths)):
        raise ValueError('Need exactly one unequal pair')
    if t<k:return 0
    H=sum(x for x,_ in lengths[:k])
    R=sum(x for x,_ in lengths[k+1:t+1])
    if H+R+q<L:
        view=((1<<(t+1))-1)^(1<<k)
        if t>k and lengths[t][0]==1 and H+R+p<L:view^=1<<t
        return view
    u=max(0,L-R-p);v=max(0,L-R-q)
    mask=age=0
    for j in range(k-1,-1,-1):
        last=age+lengths[j][0]
        if max(age,u)<min(last,v):mask|=1<<j
        age=last
    return mask

def union(lengths,k,L,times):
    r=0
    for t in times:r|=exposed(lengths,k,L,t)
    return r

def project(code,k,mask):
    """Orient relative to first packet of k. A fixed complement just renames cells."""
    return (code^(-((code>>k)&1)))&mask

def literal(lengths,code,L):
    """Independent per-timestamp denominators after every pair."""
    queues=[[],[]];width=0
    for j,pair in enumerate(lengths):
        for b,n in enumerate(pair):
            q=queues[b^((code>>j)&1)]
            q.extend(range(width,width+n));width+=n
            if len(q)>L:del q[:-L]
        row=[0]*width
        for q in queues:
            d=len(q)
            for i in q[:d-(d<L)]:row[i]=2*d
        yield tuple(row)
