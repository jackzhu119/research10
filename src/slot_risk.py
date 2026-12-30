"""Risk of recognizing a target using only its position in a fixed-length list.

An experimental design check, not a test on permuted recordings. C is an L by K
table counting the people assigned each target at each test slot. A is L by K,
the frozen guess vector at each position, shared across every test person. Z is
the total expected top-1 credit over people and slots (ties already fractional).

Under a hidden uniform permutation P of all test columns, Z = <A, P C>.
Subtracting each column mean from both matrices leaves Z-E[Z]. The classical
permutation variance identity gives Var(Z) = ||A0 C0.T||_F^2/(L-1), with 0
denoting centering across slots. For independent randomizations of test rows,
add variances: replace C0.T C0 by H = diag(sum_i d_i) - sum_i d_i d_i.T/L.
Here d_i is person i's item-count vector. Identical means either way.

H - C0.T C0 positive semidefinite is necessary and sufficient for no variance
increase for *every* common probabilistic position guess A. Sufficiency follows
by taking the trace against A0.T A0. Conversely any violated direction w can
be centered over labels since both matrices annihilate constants. Add and
subtract a sufficiently small multiple of w to two otherwise uniform slots.
This gives a legal scoring vector showing strict failure, not necessarily a
failure of a particular hard predictor. Check per actual design. Do not infer
stochastic dominance or a smaller tail at every cutoff from a variance ratio.

Does not cover an observer of held-out labels, subject-specific guesses,
past instructions, target-driven display changes, EEG or feedback. Normalize
rates by nL. See Hoeffding (1951) for the random permutation identity.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from counter_schedule import encode
from position_plan import assign,check_plan


def prepare(train,held,seed=None):
    a,b=np.asarray(train),np.asarray(held)
    if (a.ndim not in (2,3) or a.shape[1:]!=b.shape[1:] or len(a)<1 or len(b)<2 or a.shape[1]<2
        or a.dtype.kind not in 'iuU' or b.dtype.kind not in 'iuU' or
        ((a.dtype.kind=='U')!=(b.dtype.kind=='U'))):
        raise ValueError('Need compatible nonempty training and evaluation matrices')
    names,z=encode(np.concatenate([a,b]))
    n=len(names)
    x,y=z[:len(a)],z[len(a):]
    count=table(x,n)
    m=count==count.max(1,keepdims=True)
    guess=m/m.sum(1,keepdims=True)
    # Plan with the held inventory alone. Its labels need not all be in training.
    out=assign(b,seed)
    check_plan(b,out)
    lookup={tuple(row):i for i,row in enumerate(names)}
    plan=np.array([lookup[tuple(t)]for t in out.reshape(len(b)*b.shape[1],-1)]).reshape(y.shape)
    return guess,y,plan


def table(y,k):
    return np.stack([np.bincount(r,minlength=k)for r in y.T])


def gram(y,k):
    n,L=y.shape
    count=table(y,k)
    d=table(y.T,k)
    total=d.sum(0)
    # Start from integer products. Using L times each matrix makes zeros exact.
    h=(L*np.diag(total)-d.T@d)/L
    g=(L*(count.T@count)-np.outer(total,total))/L
    return count,d,h,g


def ratio(h,g):
    s,v=np.linalg.eigh(h)
    keep=s>max(1.,s.max())*1.e-11
    if not np.allclose(g@v[:,~keep],0,atol=1.e-8,rtol=0):
        raise ValueError('Inconsistent support')
    if not keep.any():return 0.,np.zeros(len(h))
    z=v[:,keep]/np.sqrt(s[keep])
    values,w=np.linalg.eigh(z.T@g@z)
    x=z@w[:,-1];x-=x.mean()
    x/=2*len(x)*abs(x).max()
    return float(max(0.,values[-1])),x


def variance(guess,matrix,n):
    a=guess-guess.mean(0)
    L=len(a)
    score=float(np.sum((a@matrix)*a))/((L-1)*(n*L)**2)
    if score< -1.e-13:raise ArithmeticError("Negative variance")
    return max(0.,score)


def extreme(m,maximize=True):
    row,col=linear_sum_assignment(m,maximize=maximize)
    return float(m[row,col].sum())


def profile(guess,held,balanced):
    a=np.asarray(guess,float)
    y,p=map(np.asarray,(held,balanced))
    if y.ndim!=2 or y.shape!=p.shape or min(y.shape)<2 or y.dtype.kind not in 'iu' or p.dtype.kind not in 'iu':
        raise ValueError("Missing inventory or plan")
    n,L=y.shape
    if a.ndim!=2 or len(a)!=L or np.any(a<0)or not np.allclose(a.sum(1),1.,rtol=0,atol=1e-10):
        raise ValueError("Guesses must be probabilities")
    k=a.shape[1]
    if y.min()<0 or y.max()>=k or not np.array_equal(np.sort(y,axis=1),np.sort(p,axis=1)):
        raise ValueError("Mismatched quotas or unknown item")
    c,d,h,g=gram(p,k)
    total=d.sum(0)
    rho,x=ratio(h,g)
    cert=np.linalg.eigvalsh(h-g)[0]
    assert (rho<=1.+1.e-8)==(cert>=-1.e-8)
    if rho>1.+1.e-8:
        w=np.ones((L,k))/k
        w[0]+=x;w[1]-=x
        assert w.min()>0 and np.allclose(w.sum(1),1)
        assert variance(w,g,n)>variance(w,h,n)
        np.testing.assert_allclose(variance(w,g,n)/variance(w,h,n),rho,rtol=1.e-7)
    count=n*L
    std=np.sqrt(variance(a,h,n))
    std_plan=np.sqrt(variance(a,g,n))
    expected=a.mean(0)@total/count
    raw=a[np.arange(L)[None,:],y].mean()
    # Optimize only the possible secret permutation, with the reference frozen.
    peak=extreme(a@c.T)/count
    peak_ind=sum(extreme(a[:,row])for row in y)/count
    ceiling=c.max(1).sum()/count
    assert expected<=peak+1.e-10 and peak<=min(peak_ind,ceiling)+1.e-10
    np.testing.assert_allclose((a@c.T).mean()/n,expected,atol=1.e-12)
    return dict(held=n,slots=L,options=k,recorded=raw,constant=total.max()/count,
             expected=expected,ind_sd=std,balanced_sd=std_plan,
             ind_max=peak_ind,balanced_max=peak,balanced_ceiling=ceiling,
             all_rules_ratio=rho,all_rules_nonincrease=int(cert>=-1.e-8),
             min_eigenvalue=cert,zero_excess=int(c.max(1).sum()==total.max()))


def simulate(a,y,plan,seed,draws=20000):
    """Two separate randomizations. Seeds are for diagnostics only."""
    n,L=y.shape
    result=np.empty((draws,2))
    weights=a@table(plan,a.shape[1]).T
    rng=np.random.default_rng(seed)
    step=max(1,min(1000,500000//(n*L)))
    for start in range(0,draws,step):
        ix=slice(start,min(draws,start+step))
        size=len(result[ix])
        m=rng.permuted(np.broadcast_to(y,(size,n,L)),axis=2)
        result[ix,0]=a[np.arange(L),m].mean((1,2))
        perm=rng.permuted(np.broadcast_to(np.arange(L),(size,L)),axis=1)
        result[ix,1]=weights[np.arange(L),perm].sum(1)/(n*L)
    return result
