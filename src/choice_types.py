"""S237. Carryover-safe finite path audit under explicit choice laws.

Whittle (1955), Pethel and Hahs (2014): continuations conditional on fixed
transition counts are uniform for a homogeneous autonomous Markov chain.
We use their conditional sampler probabilities, without drawing surrogates.

The conditioning argument still works with side information, but it must be
made at *each step*. Given past choices and observations, and now the current
score U, assume the next choice is autonomous with a common transition
table over the rest of the fixed segment. That is, even given U, the
conditional law is the specified function of the current state alone.
After integrating over all FUTURE scores, the probability of each remaining
completion is a product of powers of these transition probabilities. Each
completion of the observed type has the same value. The observed current
score can depend on earlier choices, including the identities of previously
revealed symbols. The probability of a symbol now is exactly the fraction
of remaining completions that begin with that symbol. Do not condition on
the later scores or permute the whole path keeping such scores frozen.

Given this probability vector p, the score payoff minus p dot the payoffs
has conditional mean zero. Use rank_evidence.log_average for a nonnegative
mixture of martingales with a *common* strength. Reveal one segment's type
at a time after its initial prefix. Resets can have different transition
parameters predictable at segment start. At the prespecified end, tower
conditioning over resets and integration in strength give mean one. The
minimum over a finite set of such e-values tests their union by domination;
average such minima across people (arbitrary dependence). These are audits
with retrospective side information for computing p. They are not cue-time
predictions and they do not justify a sequential peek into future segments.

Permutation rank is a causal, invertible change of alphabet when the
prefix through the penultimate distinct option is held fixed. For each
choice use its rank among the previously chosen distinct targets starting
with most recent, the last unseen item at the end. Move it to the front.
Apply the argument to rank symbols under explicit rank-transition nulls.
These allow arbitrary induced dependence on previous physical choices.
They do not include all physical history strategies or informative gaps.
"""
from collections import Counter
from math import factorial,prod,log2
import numpy as np

def det(m):
    """Fraction-free Bareiss elimination over integers. Empty cofactor is 1."""
    a=[list(map(int,row))for row in m]
    n=len(a)
    if any(len(r)!=n for r in a):raise ValueError('nonsquare')
    sign=1;p=1
    for i in range(n-1):
        if a[i][i]==0:
            r=next((r for r in range(i+1,n)if a[r][i]),None)
            if r is None:return 0
            a[i],a[r]=a[r],a[i];sign*=-1
        v=a[i][i]
        for j in range(i+1,n):
            for k in range(i+1,n):
                u,b=divmod(v*a[j][k]-a[j][i]*a[i][k],p)
                if b:raise ArithmeticError
                a[j][k]=u
            a[j][i]=0
        p=v
    return sign*a[-1][-1] if n else 1

def trails(edges,start,end):
    """Indistinguishable parallel transitions. Isolated vertices are removed."""
    out=Counter();inc=Counter();divisor=1
    for (i,j),v in edges.items():
        if int(v)!=v or v<0:raise ValueError('negative or fractional')
        if not v:continue
        out[i]+=int(v);inc[j]+=int(v);divisor*=factorial(int(v))
    if not out:return int(start==end)
    vs=set(out)|set(inc)|{start,end}
    if any(out[i]-inc[i]!=(i==start)-(i==end) for i in vs):return 0
    keys=sorted(vs-{end})
    m=[[(out[i] if i==j else 0)-int(edges.get((i,j),0)) for j in keys]for i in keys]
    trees=det(m)
    if not trees:return 0
    value=trees*factorial(out[end])*prod(factorial(out[i]-1)for i in keys)
    n,r=divmod(value,divisor)
    if r or n<=0:raise ArithmeticError
    return n

def stack_encode(y,c):
    """Maps rank (column) to physical label at each row. Unavailable prefix = -1."""
    perm=[];z=[];q=[]
    for label in y:
        if len(perm)==c-1:perm.extend(i for i in range(c) if i not in perm)
        if len(perm)==c:
            q.append(perm[:]);z.append(perm.index(label))
        else:
            q.append([-1]*c);z.append(-1)
        if label in perm:perm.remove(label)
        perm.insert(0,int(label))
    return np.array(z,dtype=int),np.asarray(q,dtype=int).reshape(-1,c)

def word(st,c):
    r=0
    for value in st:r=r*c+int(value)
    return r

def raw_law(y,c,k):
    """For each token yield integer child counts, parent count, context and row totals."""
    n=len(y)
    if n<=k:return
    if k==0:
        a=[int(v)for v in np.bincount(y,minlength=c)]
        scale=factorial(n)//prod(map(factorial,a))
        for i,val in enumerate(y):
            h=sum(a)
            counts=[scale*v//h for v in a]
            yield counts,scale,0,a[:]
            scale=counts[val];a[val]-=1
        assert scale==1
        return
    contexts=[word(y[i:i+k],c)for i in range(n+1-k)]
    edges=Counter(zip(contexts,contexts[1:]))
    last=contexts[-1];total=trails(edges,contexts[0],last)
    if total<=0:raise ValueError('impossible path')
    mask=c**(k-1)
    for t,a in enumerate(contexts[:-1]):
        b=contexts[t+1];start=(a%mask)*c
        rows=[edges[a,j]for j in range(start,start+c)]
        ct=[0]*c
        for label,v in enumerate(rows):
            if not v:continue
            j=start+label
            edges[a,j]-=1
            ct[label]=trails(edges,j,last)
            edges[a,j]+=1
        if sum(ct)!=total or ct[y[t+k]]<=0:raise ArithmeticError
        yield ct,total,a,rows
        total=ct[y[t+k]];edges[a,b]-=1
    assert total==1 and not any(edges.values())

def law(y,c,k,use_rank=False):
    """Audit record in encoded coordinates. The raw observed prefix is only conditioned on."""
    y=np.asarray(y)
    if c<2 or k<0 or int(k)!=k or not len(y) or y.ndim!=1 or not np.isin(y,np.arange(c)).all():raise ValueError
    y=y.astype(int);n=len(y)
    if use_rank:z,order=stack_encode(y,c)
    else:z=y.copy();order=np.tile(np.arange(c),(n,1))
    offset=np.count_nonzero(z==-1);active=np.arange(n)>=offset+k
    context=np.full(n,-1,int)
    p=np.zeros((n,c));p0=np.zeros_like(p);bits=0;bad=np.zeros(n,bool)
    for i,(weights,total,ctx,counts) in enumerate(raw_law(z[offset:].tolist(),c,k),offset+k):
        if i==offset+k:bits=log2(total)
        den=sum(counts)
        bad[i]=any(u*den!=v*total for u,v in zip(weights,counts))
        context[i]=ctx
        p[i]=[v/total for v in weights];p0[i]=np.array(counts)/den
    if (context>=0).sum()!=active.sum():raise ArithmeticError
    if not np.allclose(-np.log2(p[active,z[active]]).sum(),bits,rtol=1e-12,atol=1e-11):raise ArithmeticError
    return dict(symbol=z,order=order,active=active,p=p,proportions=p0,context=context,nonlocal_law=bad,bits=bits)
