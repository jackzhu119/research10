"""Prospective cue scheduling for a fixed collection of participant folds.

Do not permute recorded EEG. Keep assignments within the scored fold, its
seed and any feedback hidden. Randomize physical stimuli separately. Each
row is one person with L freely permutable items, or indivisible strings
of equal length. Score each fold with *only* other folds as training data.

Criterion: the conditional probability of item j in slot t of person i
given the entire assignment outside i's fold must equal d_ij/L, the
person's prespecified item frequency. Other statistics of the hidden
sequence are not protected. A split crossing scheduling blocks is unsafe.

For a fixed item and position write X_f for its count in fold f and m_f
for its expectation under these row frequencies. The criterion implies
E[X_f | all earlier folds] = m_f in every order. For any convex function
of the sum, condition on all but the last and use Jensen's inequality on
the linear interpolation at adjacent integers. The result is bounded
below by replacing the last X_f by an independent rounding of m_f. Repeat
because the mixture of translates is convex. Thus the sum of independent
roundings is minimal in convex order *per item*. Their simultaneous
attainment follows by equitable edge coloring within each fold and an
independent uniform slot permutation in each fold. This covers expected
squared count dispersion, collision count, and empirical mutual information
(sum of x log x terms, fixed marginals). It does not prove optimality for
a maximum over items, all slot interactions or an actual EEG criterion.

For unrestricted balancing let G=sum frac(m)*(1-frac(m)) over item means.
For conditional protection let H be the corresponding sum over items and
folds. In leave-one-person-out (LOO), conditional protection forces each
column to follow the independently shuffled row law. In particular, a
uniform marginal design balanced across *the entire cohort* with H>G
cannot meet the criterion. There is also a constructive Brier comparison.

Write D_f for the centered vector of counts by item in fold f, D=sum D_f,
V=mean_t ||D||^2 and Z=mean_t sum ||D_f||^2 >= H. The other-fold signal is
D-D_f. Subtract a times this signal from any slot-constant probability
baseline for each held person. Fixed row totals make the cross term with
the baseline vanish. Before projection the total multiclass Brier gain
summed over people and averaged across slots is

    2 a (Z-V) - a^2 sum_f n_f mean_t ||D-D_f||^2.

The sum without n_f is (F-2)V+Z for F folds. Use largest fold M as an
upper bound for n_f. For globally balanced lists V=G, a=(H-G)/
(M*((F-2)*G+H)) or zero if H=G. Since a<=1/M, the new bound increases
in Z. Substituting H gives the design-only gain below. Euclidean projection
onto the simplex cannot increase squared distance to any one-hot label.
This bound needs prespecified inventories and global balance. The distinct
training-only reflection uses no such assumption and has no universal gain.
"""
import numpy as np
from counter_schedule import encode,hist,xlog,nonnegative
from position_plan import assign


def _folds(fold,n):
    a=np.asarray(fold)
    if (a.shape!=(n,)or a.dtype.kind not in 'iuU'or
            (a.dtype.kind=='U' and np.any(a==''))):
        raise ValueError('Give one nonempty fold per person')
    ix=[np.flatnonzero(a==v)for v in np.unique(a)]
    if len(ix)<2:
        raise ValueError('Need two or more nonempty folds')
    return ix


def allocate(items,fold,seed=None):
    """Balance within each fold, with independent hidden permutations.

    Use seed=None at acquisition. An explicit seed is for offline replication.
    Do not give decoders the schedule or seed. Do not group sessions of
    one person in different folds.
    """
    x=np.asarray(items)
    _,z=encode(x)
    groups=_folds(fold,len(z))
    out=np.empty_like(x)
    streams=np.random.SeedSequence(seed).spawn(len(groups))
    for ix,stream in zip(groups,streams):
        rng=np.random.default_rng(stream)
        row=x[ix]
        b=row if len(ix)==1 else assign(row,rng)
        out[ix]=b[:,rng.permutation(z.shape[1])]
    return out


def _profile(table,L):
    # table is a group-by-item inventory, L slots per person.
    n=int(table.sum())//L
    base,rest=np.divmod(table,L)
    center=table.sum(0)/L
    # Integer numerator certifies equalities even at fractional means.
    spread=sum(int(q)*(L-int(q))for q in rest.flat)
    entropy=0.
    for i in range(table.shape[1]):
        pmf=np.ones(1)
        for q in rest[:,i]:
            if q:
                pmf=np.convolve(pmf,[(L-q)/L,q/L])
        entropy+=pmf@xlog(np.arange(len(pmf))+int(base[:,i].sum()))
    info=nonnegative((entropy-xlog(center).sum())/n)
    return spread,info


def forecast(items,fold):
    """Exact expectations over randomized schedules for fixed quotas.

    V uses centered *counts*, summed across items then averaged over slots.
    Bits are empirical ordinal mutual information averaged over designs.
    The Brier guarantee is per prompt on the globally balanced comparator.
    """
    _,z=encode(items)
    n,L=z.shape;groups=_folds(fold,n)
    d=hist(z)
    per=np.stack([d[ix].sum(0)for ix in groups])
    g,gi=_profile(d.sum(0,keepdims=True),L)
    h,hi=_profile(per,L)
    u,ui=_profile(d,L)
    if not g<=h<=u or gi>hi+1.e-10 or hi>ui+1.e-10:
        raise ArithmeticError('Invalid order of expectations')
    f=len(groups);m=max(map(len,groups))
    denom=m*((f-2)*g+h)
    a=(h-g)/denom if h>g else 0.
    return dict(people=n,slots=L,items=len(d.T),folds=f,largest=m,
                global_v=g/L**2,protected_v=h/L**2,independent_v=u/L**2,
                global_bits=gi,protected_bits=hi,independent_bits=ui,
                gap=(h-g)/L**2,global_slope=a,
                global_brier_bound=a*(h-g)/(L**2*n))


def simplex(x):
    """Euclidean projection of each probability vector onto the simplex."""
    a=np.asarray(x,float)
    if a.ndim<1 or not a.shape[-1] or not np.isfinite(a).all():
        raise ValueError('Need finite class vectors')
    s=np.sort(a,axis=-1)[...,::-1]
    c=(s.cumsum(-1)-1)/np.arange(1,s.shape[-1]+1)
    rho=np.sum(s>c,axis=-1,keepdims=True)-1
    tau=np.take_along_axis(c,rho,axis=-1)
    return np.maximum(a-tau,0.)


def _counts(z,k):
    return np.stack([np.bincount(a,minlength=k)for a in z.T])


def _risk(y,q):
    n,L=y.shape
    t=np.arange(L)
    mse=(q*q).sum(1).mean()+1-2*q[t,y].mean()
    ties=q>=q.max(1,keepdims=True)-1.e-12
    hit=(ties[t,y]/ties.sum(1)).mean()
    return mse,hit


def assess(items,fold,*,global_slope=None):
    """Predictions are formed from training rows only. The optional slope
    assumes a *public design* (row quotas and global balancing). Omit it
    for retrospective assessments. The label vocabulary merely indexes
    scores; unseen items have probability zero under all methods.
    """
    names,z=encode(items)
    n,L=z.shape;k=len(names);groups=_folds(fold,n)
    if global_slope is not None and (not np.isfinite(global_slope)or global_slope<0):
        raise ValueError('Invalid design slope')
    total=_counts(z,k)
    V=float(np.sum((total-total.mean(0))**2)/L)
    out={};Z=A=C=0.
    for ix in groups:
        keep=np.ones(n,bool);keep[ix]=False
        b=_counts(z[keep],k)
        avg=b.mean(0)
        p=np.broadcast_to(avg/keep.sum(),b.shape)
        w=b-avg
        pred=dict(prior=p,peer=b/keep.sum(),reflected=simplex(p-w/keep.sum()))
        if global_slope is not None:
            pred['public']=simplex(p-global_slope*w)
        for tag,q in pred.items():
            if not np.allclose(q.sum(1),1.,rtol=0,atol=2.e-12)or np.min(q)<0:
                raise ArithmeticError('Invalid probabilities')
            loss,credit=_risk(z[ix],q)
            for key,val in [('brier',loss),('credit',credit)]:
                col=tag+'_'+key
                out[col]=out.get(col,0.)+val*len(ix)/n
        h=_counts(z[ix],k)
        Z+=np.sum((h-h.mean(0))**2)/L
        A+=len(ix)*np.sum(w*w)/L
        C+=np.sum(w*w)/L
    if abs(C-((len(groups)-2)*V+Z))>1.e-9*(1+C):
        raise ArithmeticError('Complement count identity failed')
    out.update(V=V,Z=Z,A=A)
    for tag in pred:
        if tag!='prior':
            out[tag+'_gain']=out['prior_brier']-out[tag+'_brier']
    if global_slope is not None:
        a=global_slope
        out['before_projection']=(2*a*(Z-V)-a*a*A)/n
        if out['before_projection']>out['public_gain']+1.e-10:
            raise ArithmeticError('Projection increased loss')
    return out
