"""S134. Invert two exact timestamp weight vectors. No signal or prompt input.

Use one coordinate written to exactly one of two queues. Denote the anchor
(the intervening write) by A. B is the other sign. L>=2. Require every
packet to have length at least two. The observations are the coefficients
of each timestamp in the raw first (or second) moment before and after A.
An occupied queue of size d contributes coefficient 1/(K*d) on d - [d<L]
ticks. K is the number of occupied queues. Its last tick alone is pending
when d<L. A packet is indivisible across signs. Unknown signs precede A.

1. The multiset of nonempty occupancies is known. Two denominators imply
two queues. A single denominator D for two equally filled queues has D-2
positive ticks before saturation, or D=2L positives at saturation. In one
occupied queue it has D-1 positives or D=L positives. These cases are
disjoint, since D<=L for a single queue. Two samples per packet ensure
that every occupied queue appears.

2. If only one queue was occupied, the new number of occupied queues tells
whether every earlier packet was A. With two occupied queues and at least
one underfilled, unequal prior occupancies determine which was A: only A
can increase, and an unchanged multiset means A was already saturated.
The underfilled queue has at least one positive coefficient on *each* of
its packets. Its denominator identifies them all. With equal underfilled
occupancies, B stays underfilled and is distinct after the write. Identify
its packets there. This proves uniqueness even when one queue is full.

3. If both were full, their weights reduce to two binary suffix masks. Scan
packets from newest to oldest. Let h_i be the number of retained samples,
j_i the number of these still retained after A. The first packet with
h_i>j_i is an A packet at the displaced boundary (index c). It exists
because w=min(L,anchor length)>0. All such losses are A. The first
incomplete prior packet h_i<n_i is e (or infinity). Put m=min(c,e).
On the m most recent packets both masks are complete. Their A lengths
sum to L-w-j_c if c<=e. If e<c, B has reached its boundary at e and
the recent B lengths sum to L-h_e. These are exact subset equations.

At e<c, remaining positives before c must be A and any zero before c is
B. From c onward every positive with loss is A and every unchanged
positive B, since older A timestamps cannot re-enter its shorter tail.
A zero before the last positive A can only be B. A later zero preceding
any positive B can only be A. Zeros older than the last positive of
either sign are unconstrained. Thus all intervening signs are forced.
Conversely, permuting the recent group subject to its one length equation
keeps both ages at the group boundary and every internal mask unchanged.
The oldest free assignments cannot reach either mask. Consequently the
class size equals 2^u times [z^K] product_i(1+z^n_i) on the recent group.
This statement concerns the generic moment class, not an EEG waveform.
"""
from collections import Counter
from dataclasses import dataclass
from weight_class import Class,EMPTY,spans

@dataclass(frozen=True)
class Solution:
    phase:str
    aliases:Class
    free:int=0
    recent:int=0
    subsets:int=1
    target:int=0

def occupied(weight,L):
    h=Counter(int(v) for v in weight);h.pop(0,None)
    if len(h)==2:
        if any(d%2 for d in h):raise ValueError
        return tuple(sorted(d//2 for d in h))
    if len(h)!=1:raise ValueError('Expected occupied history')
    d,num=h.popitem()
    if d<=L and num==d-int(d<L):return (d,)
    if d%2 or d>2*L or num!=d-2*int(d<2*L):raise ValueError('Bad coefficient histogram')
    return (d//2,d//2)

def subset(lengths,K):
    """Count all subsets of given length and recover common and possible members."""
    dp={0:Class(1,0,0)}
    for i,size in enumerate(lengths):
        nxt=dp.copy()
        for k,v in dp.items():
            if k+size<=K:nxt[k+size]=dp.get(k+size,EMPTY).absorb(v.set_bit(i))
        dp=nxt
    if K not in dp:raise ValueError('No subset')
    return dp[K]

def full(n,h,j,L,anchor):
    """Reverse chronological order internally. Return mask in chronological order."""
    N=len(n);c=next(i for i in range(N) if h[i]>j[i])
    e=next((i for i in range(N) if h[i]!=n[i]),N)
    m=min(c,e)
    K=L-min(anchor,L)-j[c] if c<=e else sum(n[:m])-L+h[e]
    a=subset(n[:m],K)
    end=max(i for i in range(N) if h[i])
    lastA=max(i for i in range(N) if h[i]>j[i])
    middle=0
    for i in range(m,end+1):
        if h[i]==0:other=i<lastA
        elif i<c:other=i==e
        else:other=h[i]==j[i]
        if other:middle|=1<<i
    free=N-1-end
    recent=(1<<m)-1
    old=((1<<free)-1)<<(end+1)
    def reverse(mask):return int(format(mask,f'0{N}b')[::-1],2)
    value=Class(a.count<<free,reverse(old|middle|(recent^a.common)),reverse(middle|(recent^a.union)))
    return Solution('both',value,free,m,a.count,K)

def invert(lengths,L,before,after):
    sizes=tuple(map(int,lengths));n=len(sizes)-1
    if n<1 or min(sizes)<2 or L<2:raise ValueError('Require >=2 samples per packet')
    d=occupied(before,L);q=occupied(after,L)
    tag=['neither','one','both'][sum(i==L for i in d)]
    if len(d)==1:
        code=(1<<n)-1 if len(q)==2 else 0
    elif d[0]==L:
        a=spans(sizes[:-1],before);b=spans(sizes,after)
        num=lambda v:[r[1]-r[0] if r else 0 for r in reversed(v)]
        return full(sizes[:-1][::-1],num(a),num(b[:-1]),L,sizes[-1])
    else:
        # d[0] is partial. If equal, read the unchanged B after the write.
        if d[0]==d[1]:
            marks=spans(sizes,after)[:-1];partial_is_b=True
        else:
            marks=spans(sizes[:-1],before);partial_is_b=d[0] in q
        code=sum(int(bool(m and m[2]==2*d[0])==partial_is_b)<<i for i,m in enumerate(marks))
    return Solution(tag,Class(1,code,code))
